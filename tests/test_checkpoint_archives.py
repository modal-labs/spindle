import json
import os
import shutil
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

import spindle.checkpoint_archives as checkpoint_archives
from spindle.checkpoint_archives import (
    ARCHIVE_DIRECTORY,
    ArchiveSource,
    _portable,
    _write_tar,
    materialize_archive,
)
from spindle.encoding import fingerprint


def training_source(
    directory: Path, generation: str, *, include_capture_id: bool = True
) -> ArchiveSource:
    (directory / "miles" / "adapter_state").mkdir(parents=True)
    metadata: dict[str, object] = {"checkpoint_format": "miles_adapter_state"}
    if include_capture_id:
        metadata["capture_id"] = generation
    (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "miles" / "adapter_parametrization.json").write_text("{}")
    (directory / "miles" / "adapter_state" / "weights").write_text(generation)
    return ArchiveSource(str(directory), fingerprint("metadata", metadata))


def _write_portable(
    directory: Path,
    *,
    config: dict[str, object] | str | None = None,
    tensors: dict[str, np.ndarray] | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if config is None:
        config = {
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 4,
            "target_modules": ["gate_proj"],
        }
    (directory / "adapter_config.json").write_text(
        config if isinstance(config, str) else json.dumps(config)
    )
    if tensors is None:
        tensors = {
            "base_model.model.layers.0.mlp.experts.0.gate_proj.lora_A.weight": np.ones(
                (2, 4), dtype=np.float32
            ),
            "base_model.model.layers.0.mlp.experts.0.gate_proj.lora_B.weight": np.ones(
                (4, 2), dtype=np.float32
            ),
        }
    save_file(tensors, directory / "adapter_model.safetensors")


def test_export_restarts_and_concurrent_readers_share_result(tmp_path: Path) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "first")
    conversions = 0

    def convert(capture: Path, destination: Path) -> None:
        nonlocal conversions
        conversions += 1
        assert not destination.is_relative_to(directory)
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        if conversions == 1:
            raise OSError("disk full")
        (destination / "adapter_model.safetensors").write_bytes(
            (capture / "miles" / "adapter_state" / "weights").read_bytes()
        )

    with pytest.raises(OSError, match="disk full"):
        materialize_archive(source, convert=convert)
    cache = directory / ARCHIVE_DIRECTORY
    assert not list(cache.iterdir())
    abandoned = cache / ".building-interrupted"
    abandoned.mkdir()
    (abandoned / "archive").write_bytes(b"partial")
    os.utime(abandoned, (0, 0))
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(materialize_archive, source, convert=convert) for _ in range(4)
        ]
        archives = {job.result() for job in jobs}
    assert not abandoned.exists()
    assert conversions == 2 and len(archives) == 1
    with tarfile.open(archives.pop()) as archive:
        member = archive.extractfile("adapter_model.safetensors")
        assert member is not None and member.read() == b"first"


def test_replacement_during_convert_cannot_publish_under_new_name(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "first")
    started = threading.Event()
    resume = threading.Event()

    def convert(capture: Path, destination: Path) -> None:
        started.set()
        assert resume.wait(5)
        assert (capture / "miles" / "adapter_state" / "weights").read_text() == "first"
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        (destination / "adapter_model.safetensors").write_text("first")

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(materialize_archive, source, convert=convert)
        assert started.wait(5)
        directory.rename(tmp_path / "previous")
        training_source(directory, "second")
        resume.set()
        with pytest.raises(FileNotFoundError, match="replaced"):
            job.result()
    assert not (directory / ARCHIVE_DIRECTORY).exists()
    with pytest.raises(FileNotFoundError, match="replaced"):
        materialize_archive(source, convert=convert)


def test_before_publish_detects_remote_delete_and_cleans_staging(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "first")

    def convert(capture: Path, destination: Path) -> None:
        assert not destination.is_relative_to(directory)
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        (destination / "adapter_model.safetensors").write_text("first")

    with pytest.raises(FileNotFoundError):
        materialize_archive(
            source,
            convert=convert,
            serialized=True,
            before_publish=lambda: shutil.rmtree(directory),
        )
    assert not directory.exists()

    source2 = training_source(directory, "second")
    cache = directory / ARCHIVE_DIRECTORY
    cache.mkdir()
    stranded = cache / ".building-killed-worker"
    stranded.mkdir()
    (stranded / "partial.tar").write_bytes(b"stale")
    archive = materialize_archive(
        source2, convert=convert, serialized=True, before_publish=lambda: None
    )
    assert archive.is_file()
    assert not stranded.exists()


def test_cache_invalidates_on_conversion_key_and_corrupted_tar(tmp_path: Path) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "first")
    builds = 0

    def convert(capture: Path, destination: Path) -> None:
        nonlocal builds
        builds += 1
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        (destination / "adapter_model.safetensors").write_text(f"build-{builds}")

    key_v1 = {"converter_commit": "aaa", "lora_dropout": 0.0, "hf_config_sha256": "111"}
    first = materialize_archive(source, convert=convert, conversion_key=key_v1)
    assert builds == 1
    assert materialize_archive(source, convert=convert, conversion_key=key_v1) == first
    assert builds == 1

    # Truncating the cached archive forces a rebuild instead of serving 0 bytes.
    first.write_bytes(b"")
    rebuilt = materialize_archive(source, convert=convert, conversion_key=key_v1)
    assert rebuilt == first and builds == 2 and rebuilt.stat().st_size > 0

    # Bit-level corruption with unchanged size also triggers a rebuild.
    data = bytearray(rebuilt.read_bytes())
    data[0] ^= 0xFF
    rebuilt.write_bytes(bytes(data))
    materialize_archive(source, convert=convert, conversion_key=key_v1)
    assert builds == 3

    # Changing converter commit, dropout, or base config digest invalidates cache.
    key_v2 = {**key_v1, "lora_dropout": 0.05}
    second = materialize_archive(source, convert=convert, conversion_key=key_v2)
    assert second != first and builds == 4
    assert not first.exists()
    assert not first.with_name(f"{first.name}.json").exists()


def test_legacy_dcp_without_capture_id_avoids_rehashing_on_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "legacy", include_capture_id=False)
    distcp = directory / "miles" / "adapter_state" / "__0_0.distcp"
    distcp.write_bytes(b"optimizer-and-weights")

    def convert(capture: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        (destination / "adapter_model.safetensors").write_text("converted")

    first = materialize_archive(source, convert=convert)
    real_digest = checkpoint_archives._digest
    hashed: list[str] = []

    def tracking_digest(path: Path) -> str:
        hashed.append(path.name)
        return real_digest(path)

    monkeypatch.setattr(checkpoint_archives, "_digest", tracking_digest)
    assert materialize_archive(source, convert=convert) == first
    assert "__0_0.distcp" not in hashed


@pytest.mark.parametrize(
    ("config", "tensors", "expected"),
    [
        (None, None, True),
        (
            None,
            {
                "base_model.model.layers.0.gate_proj.lora_A.weight": np.ones(
                    (2, 4), dtype=np.float32
                )
            },
            False,
        ),
        (
            None,
            {
                "base_model.model.layers.0.gate_proj.lora_A.weight": np.ones(
                    (3, 4), dtype=np.float32
                ),
                "base_model.model.layers.0.gate_proj.lora_B.weight": np.ones(
                    (4, 2), dtype=np.float32
                ),
            },
            False,
        ),
        ({"peft_type": "LORA", "r": 2}, None, False),
        (
            {
                "peft_type": "LORA",
                "r": 2,
                "lora_alpha": 4,
                "target_modules": ["gate_proj"],
                "use_dora": True,
            },
            None,
            False,
        ),
        ("{bad json", None, False),
    ],
)
def test_portable_validates_config_and_paired_factors(
    tmp_path: Path,
    config: dict[str, object] | str | None,
    tensors: dict[str, np.ndarray] | None,
    expected: bool,
) -> None:
    _write_portable(tmp_path / "adapter", config=config, tensors=tensors)
    assert _portable(tmp_path / "adapter") is expected


@pytest.mark.parametrize(
    ("metadata", "files", "match"),
    [
        (
            {"checkpoint_format": "miles_torch_dist", "backend": "miles"},
            ("miles/.metadata", "miles/__0_0.distcp"),
            "miles_torch_dist",
        ),
        (
            {"backend": "megatron", "parameterization": {"type": "lora"}},
            ("checkpoint_tp0_pp0.pt",),
            "Megatron rank-local",
        ),
        (
            {"backend": "megatron", "parameterization": {"type": "full"}},
            ("checkpoint_tp0_pp0.pt",),
            "Full-parameter",
        ),
    ],
)
def test_unsupported_checkpoint_formats_raise_actionable_errors(
    tmp_path: Path,
    metadata: dict[str, object],
    files: tuple[str, ...],
    match: str,
) -> None:
    directory = tmp_path / "ckpt"
    directory.mkdir()
    (directory / "metadata.json").write_text(json.dumps(metadata))
    for rel in files:
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"data")
    source = ArchiveSource(str(directory), fingerprint("metadata", metadata))
    with pytest.raises(ValueError, match=match):
        materialize_archive(source, convert=lambda src, dst: None)


def test_pax_header_for_large_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = 2**33 + 1
    with (tmp_path / "adapter_model.safetensors").open("wb") as file:
        os.ftruncate(file.fileno(), size)
    (tmp_path / "adapter_config.json").write_text("{}")
    archive = tmp_path / "test.tar"

    def stop_before_payload(*args: object, **kwargs: object) -> None:
        raise InterruptedError

    monkeypatch.setattr(tarfile, "copyfileobj", stop_before_payload)
    with pytest.raises(InterruptedError):
        _write_tar(archive, tmp_path, {})
    with tarfile.open(archive) as tar:
        member = tar.next()
        assert member is not None and member.name == "adapter_model.safetensors"
        assert member.size == size and member.pax_headers["size"] == str(size)
