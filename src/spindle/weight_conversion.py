"""Convert downloaded base weights on local disk before a trainer or sampler loads them."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

CONVERTED_WEIGHTS_ROOT = Path("/root/.cache/spindle-weights")
CONVERSIONS = ("inkling2-bf16",)
_MARKER = "spindle-conversion.json"
_INDEX = "model.safetensors.index.json"
_QUANT_CONFIG = "hf_quant_config.json"


def converted_weights_path(conversion: str) -> str:
    if conversion not in CONVERSIONS:
        raise ValueError(f"unknown weights_conversion {conversion!r}")
    return str(CONVERTED_WEIGHTS_ROOT / conversion)


def prepare_weights(conversion: str, source: str) -> str:
    """Write the converted copy of ``source`` once and return its path."""
    target = Path(converted_weights_path(conversion))
    src = Path(source)
    identity = {
        "conversion": conversion,
        "index_sha256": _sha256(src / _INDEX),
        "quant_config_sha256": _sha256(src / _QUANT_CONFIG),
    }
    marker = target / _MARKER
    if marker.is_file() and json.loads(marker.read_text()) == identity:
        return str(target)
    started = time.monotonic()
    staging = target.with_name(f".{target.name}.converting")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    convert_inkling2_bf16(src, staging)
    (staging / _MARKER).write_text(json.dumps(identity))
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
    print(
        f"spindle_weight_conversion conversion={conversion} "
        f"seconds={time.monotonic() - started:.1f}",
        flush=True,
    )
    return str(target)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_NVFP4_BLOCK = 16
_MXFP8_BLOCK = 32
_SCALE_SUFFIXES = ("_scale", "_amax", "_outer_scale_denominator")


def convert_inkling2_bf16(src: Path, dst: Path) -> None:
    """Dequantize Inkling2's NVFP4 and MXFP8 experts to BF16.

    The arithmetic matches the reference ``tools/convert_inkling2_to_bf16.py``.
    ``hf_quant_config.json`` moves the dequantized experts into its BF16 group, so
    trainers and engines treat them as plain BF16 weights.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

    def dequant_nvfp4(
        packed: torch.Tensor,
        scale: torch.Tensor,
        amax: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
        values = e2m1[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
        values = values.view(*values.shape[:-1], -1, _NVFP4_BLOCK)
        values = values * scale.float().unsqueeze(-1)
        values = values.flatten(-2) * (amax.float() / denominator.float()).view(
            -1, 1, 1
        )
        return values.to(torch.bfloat16)

    def dequant_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        values = weight.float().view(*weight.shape[:-1], -1, _MXFP8_BLOCK)
        values = values * torch.exp2(scale.float() - 127.0).unsqueeze(-1)
        return values.flatten(-2).to(torch.bfloat16)

    quant = json.loads((src / _QUANT_CONFIG).read_text())
    groups = quant["model"]["parameter_groups"]
    nvfp4 = {t for g in groups if g["compute_dtype"] == "nvfp4" for t in g["tensors"]}
    mxfp8 = {t for g in groups if g["compute_dtype"] == "mxfp8" for t in g["tensors"]}
    bf16_group = next(
        g
        for g in groups
        if g["compute_dtype"] == "bfloat16" and "fwd_output_dtype" not in g
    )
    bf16_group["tensors"] = sorted(bf16_group["tensors"] + sorted(nvfp4 | mxfp8))
    quant["model"]["parameter_groups"] = [
        g for g in groups if g["compute_dtype"] not in ("nvfp4", "mxfp8")
    ]

    weight_map = json.loads((src / _INDEX).read_text())["weight_map"]
    source_files = sorted(set(weight_map.values()))
    scales = {name + suffix for name in nvfp4 | mxfp8 for suffix in _SCALE_SUFFIXES}
    keys_by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name, filename in weight_map.items():
        if name not in scales:
            keys_by_shard[_shard_of(name)].append((filename, name))

    shard_names = sorted(keys_by_shard)
    handles = {name: safe_open(src / name, "pt", device="cpu") for name in source_files}
    output_map = {}
    total = 0
    for i, shard in enumerate(shard_names):
        tensors = {}
        for filename, key in sorted(keys_by_shard[shard], key=lambda item: item[1]):
            f = handles[filename]
            if key in nvfp4:
                tensor = dequant_nvfp4(
                    f.get_tensor(key),
                    f.get_tensor(key + "_scale"),
                    f.get_tensor(key + "_amax"),
                    f.get_tensor(key + "_outer_scale_denominator"),
                )
            elif key in mxfp8:
                tensor = dequant_mxfp8(f.get_tensor(key), f.get_tensor(key + "_scale"))
            else:
                tensor = f.get_tensor(key)
            tensors[key] = tensor.contiguous()
        filename = f"model-{i + 1:05d}-of-{len(shard_names):05d}.safetensors"
        save_file(tensors, dst / filename, metadata={"format": "pt"})
        output_map |= dict.fromkeys(tensors, filename)
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        del tensors
    handles.clear()
    (dst / _INDEX).write_text(
        json.dumps(
            {"metadata": {"total_size": total}, "weight_map": output_map}, indent=2
        )
    )
    (dst / _QUANT_CONFIG).write_text(json.dumps(quant, indent=1))
    for path in src.iterdir():
        if path.name in (*source_files, _INDEX, _QUANT_CONFIG, ".cache"):
            continue
        if path.is_dir():
            shutil.copytree(path, dst / path.name, dirs_exist_ok=True)
        else:
            shutil.copy2(path, dst / path.name)


def _shard_of(key: str) -> str:
    if ".llm.layers." in key:
        return f"layer{int(key.split('.llm.layers.')[1].split('.')[0]):02d}"
    return "visual" if ".visual." in key else "misc"
