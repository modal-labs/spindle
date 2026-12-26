"""Convert Loom snapshots to PEFT weights and import Miles adapter checkpoints."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from .loom_config import INKLING, inkling_sampler_target

if TYPE_CHECKING:
    from loom import LoRASnapshot

HF_CHECKPOINT_FORMAT = "hf_peft_lora_v2"
HF_WEIGHTS_FILENAME = "adapter_model.safetensors"
HF_CONFIG_FILENAME = "adapter_config.json"
HF_OPTIMIZER_FILENAME = "optimizer.safetensors"

_PREFIX = "base_model.model."
_SHARED_OUTER_EXPERT_PROJS = frozenset(
    {"gate_proj", "up_proj", "down_proj", "gate_up_proj"}
)


def _is_shared_outer_expert_lora(name: str) -> bool:
    """True for shared-outer `*.experts.{proj}.lora_{A,B}.weight`, False for per-expert `*.experts.{e}.{proj}...`."""
    if ".experts." not in name:
        return False
    after = name.split(".experts.", 1)[1]
    head = after.split(".", 1)[0]
    return head in _SHARED_OUTER_EXPERT_PROJS


def _sglang_target_name(module_path: str, *, preset: str | None = None) -> str:
    leaf = module_path.rsplit(".", 1)[-1]
    if preset == INKLING:
        return inkling_sampler_target(leaf)
    if module_path.endswith(".self_attn.gate_proj"):
        return "self_attn.gate_proj"
    if module_path.endswith(".mlp.gate_proj"):
        return "mlp.gate_proj"
    return leaf


def sglang_peft_bucket(
    bucket: Iterable[tuple[str, Tensor]],
) -> list[tuple[str, Tensor]]:
    """Map one bucket of Loom-native LoRA tensors to SGLang's fast PEFT layout.

    - Adds the `base_model.model.` prefix.
    - Unsqueezes 2D shared-outer ExpertLoRA tensors (`*.experts.{proj}.lora_{A,B}.weight`)
      to `[1, ...]` for SGLang shared-outer LoRA pools.
    - Passes 2D per-expert inner factors (`*.experts.{e}.{proj}.{factor}.weight`)
      straight through with zero EP all_gather.
    - Keeps GDN `in_proj_qkv` and `in_proj_z` directly without 3x `lora_A` cloning.
    """
    out: list[tuple[str, Tensor]] = []
    for name, value in bucket:
        key = _PREFIX + name.removeprefix(_PREFIX)
        if _is_shared_outer_expert_lora(key) and value.ndim == 2:
            value = value.unsqueeze(0)
        if not value.is_contiguous():
            value = value.contiguous()
        out.append((key, value))
    return out


def sglang_peft_tensors(raw: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map Loom-native LoRA tensors to SGLang's fast PEFT layout."""
    return dict(sorted(sglang_peft_bucket(raw.items())))


def sglang_peft_config(
    meta: Mapping[str, Any],
    *,
    base_model: str,
    preset: str | None = None,
    inference_mode: bool = True,
) -> dict[str, Any]:
    """Build PEFT adapter_config.json for SGLang from `loom.export.lora_slot_metadata`."""
    targets: set[str] = {
        _sglang_target_name(path, preset=preset)
        for path in meta.get("dense_paths") or ()
    }
    if meta.get("expert_bank_paths"):
        if meta.get("expert_gated", True):
            targets.add("gate_proj")
        targets.add("up_proj")
        targets.add("down_proj")
    rank = int(meta["rank"])
    alpha = meta.get("alpha", rank)
    return {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": inference_mode,
        "lora_alpha": int(alpha) if float(alpha).is_integer() else float(alpha),
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": sorted(targets),
        "task_type": "CAUSAL_LM",
    }


def sglang_peft_config_from_weights(
    weights: Mapping[str, Tensor],
    *,
    base_model: str,
    rank: int,
    preset: str | None = None,
    inference_mode: bool = True,
) -> dict[str, Any]:
    """Build SGLang PEFT adapter_config.json when only weight keys are available (legacy Loom)."""
    targets: set[str] = set()
    for key in weights:
        module_path = key.rsplit(".", 2)[0]
        targets.add(_sglang_target_name(module_path, preset=preset))
    return {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": inference_mode,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": sorted(targets),
        "task_type": "CAUSAL_LM",
    }


def peft_tensors(raw: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Split Qwen's fused GDN projections and mark shared expert factors with a singleton axis."""
    out = {}
    for name, value in raw.items():
        key = _PREFIX + name.removeprefix(_PREFIX)
        if ".experts." in key and value.ndim == 2:
            value = value.unsqueeze(0)
        out[key] = value.contiguous()

    for a in tuple(out):
        if ".linear_attn.in_proj_qkv.lora_A.weight" not in a:
            continue
        b = a.replace(".lora_A.", ".lora_B.")
        qkv_a, qkv_b = out.pop(a), out.pop(b)
        v = out[b.replace(".in_proj_qkv.", ".in_proj_z.")].size(0)
        qk = (qkv_b.size(0) - v) // 2
        for part, piece in zip("qkv", qkv_b.split((qk, qk, v)), strict=True):
            # Safetensors requires separate storage for the three identical A factors.
            out[a.replace("in_proj_qkv", f"in_proj_{part}")] = qkv_a.clone()
            out[b.replace("in_proj_qkv", f"in_proj_{part}")] = piece
    return dict(sorted(out.items()))


def peft_config(
    weights: Mapping[str, Tensor], *, base_model: str, rank: int, inference_mode: bool
) -> dict[str, Any]:
    targets = sorted({key.rsplit(".", 3)[-3] for key in weights})
    return {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": inference_mode,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": targets,
        "task_type": "CAUSAL_LM",
    }


def write_checkpoint(
    path: Path, snapshot: LoRASnapshot, metadata: dict[str, Any]
) -> None:
    """Keep public weights in PEFT format and preserve Loom's per-parameter Adam state."""
    path.mkdir(parents=True, exist_ok=True)
    weights = peft_tensors(snapshot.weights)
    config = peft_config(
        weights,
        base_model=metadata["base_model"],
        rank=snapshot.config["r"],
        inference_mode=False,
    )
    metadata["lora_config"]["target_modules"] = config["target_modules"]
    for name, payload in (("metadata.json", metadata), (HF_CONFIG_FILENAME, config)):
        (path / name).write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    save_file(weights, path / HF_WEIGHTS_FILENAME, metadata={"format": "pt"})
    if snapshot.optimizer_state is not None:
        state = dict(snapshot.optimizer_state)
        state["step"] = torch.tensor(metadata["optimizer_step"], dtype=torch.int64)
        save_file(state, path / HF_OPTIMIZER_FILENAME, metadata={"format": "pt"})


def _native_tensors(
    tensors: Mapping[str, Tensor], shapes: Mapping[str, torch.Size]
) -> dict[str, Tensor]:
    """Rejoin GDN projections and unpack Miles' fused gate and up factors."""
    out = {name.removeprefix(_PREFIX): t for name, t in tensors.items()}
    for key in tuple(out):
        if ".linear_attn.in_proj_q.lora_" in key:
            q, k, v = (out.pop(key.replace("in_proj_q", f"in_proj_{p}")) for p in "qkv")
            if ".lora_A." in key:
                if not (torch.equal(q, k) and torch.equal(q, v)):
                    raise ValueError(f"Cannot pack independent GDN A factors for {key}")
                value = q
            else:
                value = torch.cat((q, k, v))
            out[key.replace("in_proj_q", "in_proj_qkv")] = value
        elif ".experts.gate_up_proj.lora_" in key:
            value = out.pop(key)
            gate, up = (value, value) if ".lora_A." in key else value.chunk(2, dim=-2)
            out[key.replace("gate_up_proj", "gate_proj")] = gate
            out[key.replace("gate_up_proj", "up_proj")] = up

    native = {}
    for name, value in out.items():
        key = _PREFIX + name if _PREFIX + name in shapes else name
        if ".experts." in key and value.ndim == 3 and len(shapes.get(key, ())) == 2:
            value = value.squeeze(0)
        native[key] = value
    return native


def _read_miles(
    path: Path, shapes: Mapping[str, torch.Size], restore_optimizer: bool
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None, int]:
    """Map Miles v0.2.0 DCP weights and moments onto the destination slot layout."""
    if (path / "miles" / "adapter_state").is_dir():
        path /= "miles"
    reader = dcp.FileSystemReader(path / "adapter_state")
    fields = ("weight", "exp_avg", "exp_avg_sq") if restore_optimizer else ("weight",)
    data = {
        key: torch.empty(entry.size, dtype=entry.properties.dtype, device="cpu")
        for key, entry in reader.read_metadata().state_dict_metadata.items()
        if isinstance(entry, TensorStorageMetadata)
        and (key in ("optimizer.step", "step") or key.rsplit(".", 1)[-1] in fields)
    }
    dcp.load(data, storage_reader=reader, no_dist=True)
    step_tensor = data.pop("optimizer.step", data.pop("step", None))
    if restore_optimizer and step_tensor is None:
        raise ValueError(f"Miles checkpoint {path} is missing optimizer.step")
    step = int(step_tensor.item()) if step_tensor is not None else 0
    if step < 0:
        raise ValueError(f"Invalid Miles optimizer step {step}")

    params = path / "adapter_parametrization.json"
    if params.is_file():
        for group in json.loads(params.read_text()).get("shared_lora_a_groups") or ():
            for member in group[1:]:
                for field in fields:
                    source = f"{group[0]}.lora_A.{field}"
                    if source in data:
                        data.setdefault(f"{member}.lora_A.{field}", data[source])

    def native(field: str) -> dict[str, Tensor]:
        return _native_tensors(
            {
                f"{key.rsplit('.', 1)[0]}.weight": value
                for key, value in data.items()
                if key.endswith(f".{field}")
            },
            shapes,
        )

    weights = native("weight")
    # Miles omits linear attention. A fresh A and zero B leave the delta zero but trainable.
    missing_gdn = set()
    generator = torch.Generator().manual_seed(0)
    for a, shape in shapes.items():
        if ".linear_attn." not in a or not a.endswith(".lora_A.weight"):
            continue
        b = a.replace(".lora_A.", ".lora_B.")
        if (a in weights) != (b in weights):
            raise ValueError(f"Incomplete linear attention adapter for {a}")
        if a not in weights:
            bound = shape[-1] ** -0.5
            weights[a] = torch.empty(shape, device="cpu").uniform_(
                -bound, bound, generator=generator
            )
            weights[b] = torch.zeros(shapes[b], device="cpu")
            missing_gdn.update((a, b))
    if not restore_optimizer:
        return weights, None, 0

    moments = {field: native(field) for field in ("exp_avg", "exp_avg_sq")}
    state = {}
    for key, shape in shapes.items():
        weight, field = key.rsplit(".", 1)
        if field == "step":
            state[key] = torch.full(
                shape, 0.0 if weight in missing_gdn else float(step), device="cpu"
            )
        elif field == "master":
            state[key] = weights[weight].float()
        elif field in moments:
            if weight in missing_gdn or not step:
                state[key] = torch.zeros(shape, device="cpu")
            elif weight in moments[field]:
                state[key] = moments[field][weight]
            else:
                raise ValueError(f"Incomplete Adam optimizer state for {weight}")
    return weights, state, step


def _peft_b_scale(path: Path, *, expected_rank: int, restore_optimizer: bool) -> float:
    cfg_file = path / HF_CONFIG_FILENAME
    if not cfg_file.is_file():
        return 1.0
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    for unsupported in (
        "use_dora",
        "use_rslora",
        "use_qalora",
        "rank_pattern",
        "alpha_pattern",
        "lora_bias",
    ):
        if cfg.get(unsupported):
            raise ValueError(f"Unsupported PEFT adapter feature: {unsupported}")
    cfg_r = cfg.get("r")
    if cfg_r is not None and int(cfg_r) != expected_rank:
        raise ValueError(
            f"PEFT adapter rank ({cfg_r}) does not match model rank ({expected_rank})"
        )
    alpha = cfg.get("lora_alpha")
    if alpha is None:
        return 1.0
    scale = float(alpha) / float(expected_rank)
    if scale != 1.0 and restore_optimizer:
        raise ValueError(
            f"Cannot restore optimizer state with non-unit PEFT scaling "
            f"(lora_alpha={alpha}, r={expected_rank})"
        )
    return scale


def read_checkpoint(
    path: Path,
    shapes: Mapping[str, torch.Size],
    *,
    rank: int,
    restore_optimizer: bool,
    miles: bool,
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None, int]:
    """Read detached CPU tensors. Loom validates the full snapshot before installing it."""
    if miles:
        return _read_miles(path, shapes, restore_optimizer)
    scale = _peft_b_scale(path, expected_rank=rank, restore_optimizer=restore_optimizer)
    weights = _native_tensors(load_file(path / HF_WEIGHTS_FILENAME), shapes)
    if scale != 1:
        for key, value in weights.items():
            if key.endswith(".lora_B.weight"):
                weights[key] = value.float() * scale
    if not restore_optimizer:
        return weights, None, 0

    optimizer = load_file(path / HF_OPTIMIZER_FILENAME)
    if "step" not in optimizer:
        raise ValueError("Checkpoint is missing optimizer step")
    count = optimizer.pop("step")
    if count.ndim or count.dtype != torch.int64 or count.item() < 0:
        raise ValueError("Invalid checkpoint optimizer step")
    step = int(count.item())
    for name, value in optimizer.items():
        if name.endswith(".step") and value.max().item() > step:
            raise ValueError(f"Adam step for {name} exceeds checkpoint step {step}")
    return weights, optimizer, step
