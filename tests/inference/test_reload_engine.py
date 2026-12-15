import json
from pathlib import Path

import numpy as np
import pytest
import xxhash
from safetensors import safe_open
from safetensors.numpy import save_file

from spindle.backends.megatron_runtime.fft.delta import _compress_overwrite
from spindle.inference.reload_engine import _apply_delta, _locate_tensors

INDEX = "model.safetensors.index.json"


def write_checkpoint(
    directory: Path,
    tensors: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    directory.mkdir()
    save_file(tensors, directory / "shard.safetensors", metadata=metadata)
    index = {"weight_map": dict.fromkeys(tensors, "shard.safetensors")}
    if metadata is not None:
        index["metadata"] = {
            "version": 1,
            "base_version": 0,
            "delta_encoding": "overwrite",
            "compression_format": "zstd",
            "checksum_format": "xxh3-128",
        }
    (directory / INDEX).write_text(json.dumps(index))


def overwrite(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, str]:
    old, new = before.view(np.uint8).ravel(), after.view(np.uint8).ravel()
    positions = np.flatnonzero(old != new)
    return _compress_overwrite(positions, new[positions]), xxhash.xxh3_128(
        new
    ).hexdigest()


def test_delta_is_applied_in_place_to_the_local_checkpoint(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    base = {
        "a": rng.standard_normal((4, 8)).astype(np.float32),
        "b": rng.standard_normal(16).astype(np.float32),
    }
    updated = {"a": base["a"].copy(), "b": base["b"]}
    updated["a"][1, 3] += 1.0
    compressed, checksum = overwrite(base["a"], updated["a"])
    write_checkpoint(tmp_path / "ckpt", base)
    write_checkpoint(tmp_path / "v1", {"a": compressed}, metadata={"a": checksum})

    _apply_delta(tmp_path / "v1", 1, _locate_tensors(tmp_path / "ckpt"))

    with safe_open(tmp_path / "ckpt" / "shard.safetensors", framework="numpy") as f:
        for name, expected in updated.items():
            np.testing.assert_array_equal(f.get_tensor(name), expected)


def test_delta_for_the_wrong_version_is_rejected(tmp_path: Path) -> None:
    base = {"a": np.zeros(4, dtype=np.float32)}
    compressed, checksum = overwrite(base["a"], np.ones(4, dtype=np.float32))
    write_checkpoint(tmp_path / "ckpt", base)
    write_checkpoint(tmp_path / "v1", {"a": compressed}, metadata={"a": checksum})
    with pytest.raises(ValueError, match="unsupported FFT delta metadata"):
        _apply_delta(tmp_path / "v1", 2, _locate_tensors(tmp_path / "ckpt"))
