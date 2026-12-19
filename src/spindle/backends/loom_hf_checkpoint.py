"""Universal canonical HF PEFT LoRA checkpoint format and Miles v0.2.0 DCP reader for Loom."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.tensor import DTensor

from spindle.errors import BackendFailed

try:
    # Loom is GPU-only and absent on CPU unit test hosts.
    from loom.adapters import AdapterSlot as _LoomAdapterSlot
    from loom.layers.lora_config import LoRAConfig as _LoomLoRAConfig
    from loom.optimizer.adam import MasterAdamW as _LoomMasterAdamW
    from loom.parallelism import expert_shards as _loom_expert_shards
except ImportError:
    _LoomAdapterSlot = None
    _LoomLoRAConfig = None
    _LoomMasterAdamW = None
    _loom_expert_shards = None

HF_CHECKPOINT_FORMAT = "hf_peft_lora_v1"
LEGACY_LOOM_FORMAT = "loom.native.v1"
HF_WEIGHTS_FILENAME = "adapter_model.safetensors"
HF_CONFIG_FILENAME = "adapter_config.json"
HF_OPTIMIZER_FILENAME = "optimizer.safetensors"
MILES_SUBDIR = "miles"
MILES_ADAPTER_STATE_DIR = "adapter_state"
MILES_PARAMETRIZATION_FILENAME = "adapter_parametrization.json"
MILES_STEP_KEY = "optimizer.step"

_MOMENT_FIELDS = ("exp_avg", "exp_avg_sq", "master")


def _slice_to_rank(key: str, tensor: torch.Tensor, rank: int) -> torch.Tensor:
    if not tensor.ndim:
        return tensor
    axis = -2 if ".lora_A" in key else -1
    if tensor.size(axis) == rank:
        return tensor
    return tensor.narrow(axis, 0, rank)


def _strip_peft_prefix(key: str) -> str:
    return key.removeprefix("base_model.model.")


def _add_peft_prefix(key: str) -> str:
    return key if key.startswith("base_model.model.") else f"base_model.model.{key}"


def _loom_to_hf_tensors(
    raw: Mapping[str, torch.Tensor], *, qk_dim: int | None, v_dim: int | None
) -> dict[str, torch.Tensor]:
    """Convert Loom slot tensors (weights or one optimizer moment field) to canonical HF PEFT."""
    normalized: dict[str, torch.Tensor] = {}
    for name, tensor in raw.items():
        value = tensor.clone()
        if ".experts." in name and value.ndim == 2:
            value = value.unsqueeze(0)
        normalized[name] = value

    for a_key in tuple(normalized):
        if ".linear_attn.in_proj_qkv.lora_A.weight" not in a_key:
            continue
        b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
        if b_key not in normalized:
            continue
        qkv_a = normalized.pop(a_key)
        qkv_b = normalized.pop(b_key)
        if qk_dim is not None and v_dim is not None:
            qk, v = qk_dim, v_dim
        else:
            z_b_key = b_key.replace(".in_proj_qkv.", ".in_proj_z.")
            if z_b_key not in normalized:
                raise ValueError(f"Cannot infer GDN Q/K/V split sizes for {b_key}")
            v = int(normalized[z_b_key].size(0))
            qk_total = int(qkv_b.size(0)) - v
            if qk_total <= 0 or qk_total % 2:
                raise ValueError(f"Invalid GDN qkv shape for {b_key}: {qkv_b.shape}")
            qk = qk_total // 2
        for part, b_piece in zip("qkv", qkv_b.split((qk, qk, v), dim=0), strict=True):
            normalized[a_key.replace("in_proj_qkv", f"in_proj_{part}")] = qkv_a.clone()
            normalized[b_key.replace("in_proj_qkv", f"in_proj_{part}")] = (
                b_piece.clone()
            )

    return {_add_peft_prefix(k): v for k, v in sorted(normalized.items())}


def _hf_to_loom_tensors(
    hf_tensors: Mapping[str, torch.Tensor], expected_keys: set[str]
) -> dict[str, torch.Tensor]:
    """Convert canonical HF PEFT tensors (weights or one moment field) to Loom slot keys."""
    out: dict[str, torch.Tensor] = {
        _strip_peft_prefix(k): v for k, v in hf_tensors.items()
    }

    for qkv_a_key in sorted(
        k for k in expected_keys if ".linear_attn.in_proj_qkv.lora_A.weight" in k
    ):
        qkv_b_key = qkv_a_key.replace(".lora_A.weight", ".lora_B.weight")
        if qkv_a_key in out and qkv_b_key in out:
            continue
        q_a = qkv_a_key.replace("in_proj_qkv", "in_proj_q")
        k_a = qkv_a_key.replace("in_proj_qkv", "in_proj_k")
        v_a = qkv_a_key.replace("in_proj_qkv", "in_proj_v")
        q_b = qkv_b_key.replace("in_proj_qkv", "in_proj_q")
        k_b = qkv_b_key.replace("in_proj_qkv", "in_proj_k")
        v_b = qkv_b_key.replace("in_proj_qkv", "in_proj_v")
        if all(key in out for key in (q_a, k_a, v_a, q_b, k_b, v_b)):
            a_q, a_k, a_v = out.pop(q_a), out.pop(k_a), out.pop(v_a)
            if not (
                torch.allclose(a_q, a_k, atol=1e-6, rtol=0)
                and torch.allclose(a_q, a_v, atol=1e-6, rtol=0)
            ):
                raise ValueError(
                    f"Cannot pack independent in_proj_{{q,k,v}} lora_A tensors into {qkv_a_key}"
                )
            out[qkv_a_key] = a_q
            out[qkv_b_key] = torch.cat(
                (out.pop(q_b), out.pop(k_b), out.pop(v_b)), dim=0
            )

    for gu_a_key in tuple(out):
        if ".experts.gate_up_proj.lora_A.weight" not in gu_a_key:
            continue
        gate_a = gu_a_key.replace("gate_up_proj", "gate_proj")
        up_a = gu_a_key.replace("gate_up_proj", "up_proj")
        if gate_a not in expected_keys or up_a not in expected_keys:
            continue
        gu_b_key = gu_a_key.replace(".lora_A.weight", ".lora_B.weight")
        gate_b = gu_b_key.replace("gate_up_proj", "gate_proj")
        up_b = gu_b_key.replace("gate_up_proj", "up_proj")
        a_val = out.pop(gu_a_key)
        b_val = out.pop(gu_b_key)
        half = b_val.size(-2) // 2
        b_gate, b_up = b_val.split((half, half), dim=-2)
        out[gate_a] = a_val
        out[up_a] = a_val.clone()
        out[gate_b] = b_gate.contiguous()
        out[up_b] = b_up.contiguous()

    return out


def _gather_to_cpu(
    tensor: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup | None,
    is_sharded: bool,
    is_writer: bool,
) -> torch.Tensor | None:
    value = tensor.detach()
    if isinstance(value, DTensor):
        value = value.full_tensor()
    if ep_group is not None and is_sharded:
        local = value.contiguous()
        full = local.new_empty(
            (dist.get_world_size(ep_group) * local.size(0), *local.shape[1:])
        )
        dist.all_gather_into_tensor(full, local, group=ep_group)
        return full.to(device="cpu", non_blocking=False) if is_writer else None
    return value.to(device="cpu", copy=True, non_blocking=False) if is_writer else None


def stage_hf_peft_snapshot(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    named_params: Mapping[str, nn.Parameter],
    base_model: str,
    rank: int,
    qk_dim: int | None,
    v_dim: int | None,
) -> Callable[[Path], None] | None:
    """D2H-stage one slot in canonical HF PEFT format; returns an off-GPU write(dir) closure."""
    is_writer = (not dist.is_initialized()) or dist.get_rank() == 0
    ep = getattr(model, "expert_parallel", None)
    ep_group: dist.ProcessGroup | None = ep.group if ep is not None else None
    sharded: set[nn.Parameter] = (
        _loom_expert_shards(model)
        if ep is not None and _loom_expert_shards is not None
        else set()
    )

    weights_cpu: dict[str, torch.Tensor] = {}
    moments_cpu: dict[str, dict[str, torch.Tensor]] = {f: {} for f in _MOMENT_FIELDS}
    step_val = 0

    for name in sorted(named_params):
        param = named_params[name]
        is_sharded = ep_group is not None and param in sharded
        w_cpu = _gather_to_cpu(
            _slice_to_rank(name, param.detach(), rank),
            ep_group=ep_group,
            is_sharded=is_sharded,
            is_writer=is_writer,
        )
        if w_cpu is not None:
            weights_cpu[name] = w_cpu

        if optimizer is not None:
            st = optimizer.state.get(param)
            if st:
                step_t = st.get("step")
                if isinstance(step_t, torch.Tensor):
                    step_val = max(step_val, int(step_t.item()))
                for field in _MOMENT_FIELDS:
                    val = st.get(field)
                    if not isinstance(val, torch.Tensor):
                        continue
                    m_cpu = _gather_to_cpu(
                        _slice_to_rank(name, val.detach(), rank),
                        ep_group=ep_group,
                        is_sharded=is_sharded,
                        is_writer=is_writer,
                    )
                    if m_cpu is not None:
                        moments_cpu[field][name] = m_cpu

    if not is_writer:
        return None

    include_optimizer = optimizer is not None

    return partial(
        _write_hf_peft_snapshot,
        weights_cpu=weights_cpu,
        moments_cpu=moments_cpu,
        base_model=base_model,
        rank=rank,
        qk_dim=qk_dim,
        v_dim=v_dim,
        include_optimizer=include_optimizer,
        step_val=step_val,
    )


def _write_hf_peft_snapshot(
    staging_dir: Path,
    *,
    weights_cpu: dict[str, torch.Tensor],
    moments_cpu: dict[str, dict[str, torch.Tensor]],
    base_model: str,
    rank: int,
    qk_dim: int | None,
    v_dim: int | None,
    include_optimizer: bool,
    step_val: int,
) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    resolved_qk, resolved_v = qk_dim, v_dim
    if resolved_qk is None or resolved_v is None:
        for key, tensor in weights_cpu.items():
            if ".linear_attn.in_proj_qkv.lora_B.weight" in key:
                z_key = key.replace(".in_proj_qkv.", ".in_proj_z.")
                if z_key in weights_cpu:
                    resolved_v = int(weights_cpu[z_key].size(0))
                    resolved_qk = (int(tensor.size(0)) - resolved_v) // 2
                break
    hf_weights = _loom_to_hf_tensors(weights_cpu, qk_dim=resolved_qk, v_dim=resolved_v)
    target_modules = sorted(
        {
            _strip_peft_prefix(k)
            .removesuffix(".lora_A.weight")
            .removesuffix(".lora_B.weight")
            .rsplit(".", 1)[-1]
            for k in hf_weights
        }
    )
    adapter_config = {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": False,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
    (staging_dir / HF_CONFIG_FILENAME).write_text(
        json.dumps(adapter_config, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    save_file(
        {k: v.contiguous() for k, v in hf_weights.items()},
        str(staging_dir / HF_WEIGHTS_FILENAME),
        metadata={"format": "pt"},
    )
    if include_optimizer:
        flat_opt: dict[str, torch.Tensor] = {
            "step": torch.tensor(step_val, dtype=torch.int64)
        }
        for field in _MOMENT_FIELDS:
            if not moments_cpu[field]:
                continue
            hf_field = _loom_to_hf_tensors(
                moments_cpu[field], qk_dim=resolved_qk, v_dim=resolved_v
            )
            for key, tensor in hf_field.items():
                flat_opt[f"{key}.{field}"] = tensor.contiguous()
        save_file(
            flat_opt,
            str(staging_dir / HF_OPTIMIZER_FILENAME),
            metadata={"format": "pt"},
        )


def _resolve_miles_dir(path: Path) -> Path | None:
    for candidate in (path / MILES_SUBDIR, path):
        if (candidate / MILES_ADAPTER_STATE_DIR).is_dir():
            return candidate
    return None


def _read_miles_adapter_state_dcp(
    miles_dir: Path, *, restore_optimizer: bool
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]], int]:
    """Read Miles v0.2.0 HF-keyed adapter_state/ DCP checkpoint onto CPU."""
    state_dir = miles_dir / MILES_ADAPTER_STATE_DIR
    reader = dcp.FileSystemReader(str(state_dir))
    meta = reader.read_metadata()

    wanted_suffixes = (
        {"weight", "exp_avg", "exp_avg_sq"} if restore_optimizer else {"weight"}
    )
    to_load: dict[str, torch.Tensor] = {}
    for key, entry in meta.state_dict_metadata.items():
        if not isinstance(entry, TensorStorageMetadata):
            continue
        if key in (MILES_STEP_KEY, "step"):
            to_load[key] = torch.empty(
                entry.size, dtype=entry.properties.dtype, device="cpu"
            )
            continue
        suffix = key.rsplit(".", 1)[-1]
        if suffix in wanted_suffixes:
            to_load[key] = torch.empty(
                entry.size, dtype=entry.properties.dtype, device="cpu"
            )

    dcp.load(to_load, storage_reader=reader, no_dist=True)

    step_tensor = to_load.pop(MILES_STEP_KEY, None)
    if step_tensor is None:
        step_tensor = to_load.pop("step", None)
    if restore_optimizer and step_tensor is None:
        raise ValueError(f"Miles checkpoint {miles_dir} is missing {MILES_STEP_KEY}")
    step = int(step_tensor.item()) if step_tensor is not None else 0
    if step < 0:
        raise ValueError(f"Miles checkpoint {miles_dir} has negative step {step}")

    weights: dict[str, torch.Tensor] = {}
    moments: dict[str, dict[str, torch.Tensor]] = {f: {} for f in _MOMENT_FIELDS}
    for key, tensor in to_load.items():
        base, suffix = key.rsplit(".", 1)
        canonical = f"{base}.weight"
        if suffix == "weight":
            weights[canonical] = tensor
        elif suffix in moments:
            moments[suffix][canonical] = tensor

    param_file = miles_dir / MILES_PARAMETRIZATION_FILENAME
    if param_file.is_file():
        param_meta = json.loads(param_file.read_text(encoding="utf-8"))
        for group in param_meta.get("shared_lora_a_groups") or ():
            if len(group) < 2:
                continue
            src_a = f"{group[0]}.lora_A.weight"
            for member in group[1:]:
                dst_a = f"{member}.lora_A.weight"
                if src_a in weights and dst_a not in weights:
                    weights[dst_a] = weights[src_a].clone()
                for field in moments:
                    if src_a in moments[field] and dst_a not in moments[field]:
                        moments[field][dst_a] = moments[field][src_a].clone()

    if restore_optimizer and step > 0 and not moments["exp_avg"]:
        raise ValueError(
            f"Miles checkpoint {miles_dir} does not contain Adam optimizer moments"
        )
    return weights, moments, step


def _step_device(
    optimizer: torch.optim.Optimizer, param_device: torch.device
) -> torch.device:
    if optimizer.param_groups:
        group = optimizer.param_groups[0]
        if group.get("fused") or group.get("capturable"):
            return param_device
    return torch.device("cpu")


def _agree_across_ranks(
    local_error: str | None, group: dist.ProcessGroup | None = None
) -> None:
    if not dist.is_initialized() or dist.get_world_size(group=group) <= 1:
        if local_error is not None:
            raise ValueError(local_error)
        return
    errors: list[str | None] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(errors, local_error, group=group)
    failed = [f"rank {i}: {err}" for i, err in enumerate(errors) if err is not None]
    if failed:
        raise ValueError(
            f"checkpoint restore aborted across ranks: {'; '.join(failed)}"
        )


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


def _stage_universal_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    named_params: Mapping[str, nn.Parameter],
    path: Path,
    rank: int,
    restore_optimizer: bool,
) -> tuple[
    list[tuple[str, nn.Parameter, torch.Tensor]],
    dict[nn.Parameter, dict[str, Any]],
    int,
]:
    miles_dir = _resolve_miles_dir(path)
    step = 0
    b_scale = 1.0
    is_miles_dcp = False
    if (path / HF_WEIGHTS_FILENAME).is_file():
        b_scale = _peft_b_scale(
            path, expected_rank=rank, restore_optimizer=restore_optimizer
        )
        hf_weights = load_file(str(path / HF_WEIGHTS_FILENAME))
        hf_moments: dict[str, dict[str, torch.Tensor]] = {f: {} for f in _MOMENT_FIELDS}
        if restore_optimizer:
            opt_file = path / HF_OPTIMIZER_FILENAME
            if not opt_file.is_file():
                raise ValueError(
                    f"Checkpoint {path} does not contain optimizer state ({HF_OPTIMIZER_FILENAME})"
                )
            flat_opt = load_file(str(opt_file))
            if "step" not in flat_opt:
                raise ValueError("Checkpoint is missing optimizer step")
            step_tensor = flat_opt.pop("step")
            if (
                step_tensor.ndim
                or step_tensor.dtype != torch.int64
                or step_tensor.item() < 0
            ):
                raise ValueError("Invalid checkpoint optimizer step")
            step = int(step_tensor.item())
            for full_key, tensor in flat_opt.items():
                base_key, field = full_key.rsplit(".", 1)
                if field in hf_moments:
                    hf_moments[field][base_key] = tensor
    elif miles_dir is not None:
        is_miles_dcp = True
        hf_weights, hf_moments, step = _read_miles_adapter_state_dcp(
            miles_dir, restore_optimizer=restore_optimizer
        )
    else:
        raise FileNotFoundError(
            f"Checkpoint {path} has neither {HF_WEIGHTS_FILENAME} nor "
            f"{MILES_SUBDIR}/{MILES_ADAPTER_STATE_DIR}/"
        )

    expected_keys = set(named_params)
    loom_weights = _hf_to_loom_tensors(hf_weights, expected_keys)
    missing = expected_keys - set(loom_weights)
    if is_miles_dcp:
        # Miles skips LoRA on GDN linear_attn layers; keep Loom's reset zero-delta init.
        missing = {k for k in missing if ".linear_attn." not in k}
    if missing:
        raise ValueError(
            f"Checkpoint is missing Loom adapter tensors: {sorted(missing)[:5]}"
        )
    unexpected = set(loom_weights) - expected_keys
    if unexpected:
        raise ValueError(
            f"Checkpoint contains unexpected Loom adapter tensors: {sorted(unexpected)[:5]}"
        )

    loom_moments: dict[str, dict[str, torch.Tensor]] = {
        field: _hf_to_loom_tensors(hf_moments[field], expected_keys)
        if hf_moments[field]
        else {}
        for field in _MOMENT_FIELDS
    }

    ep = getattr(model, "expert_parallel", None)
    sharded: set[nn.Parameter] = (
        _loom_expert_shards(model)
        if ep is not None and _loom_expert_shards is not None
        else set()
    )
    is_master_adam = _LoomMasterAdamW is not None and isinstance(
        optimizer, _LoomMasterAdamW
    )

    staged_weights: list[tuple[str, nn.Parameter, torch.Tensor]] = []
    staged_opt: dict[nn.Parameter, dict[str, Any]] = {}
    for name, param in named_params.items():
        val = loom_weights.get(name)
        if val is None:
            continue
        target_view = _slice_to_rank(name, param, rank)
        if val.ndim == target_view.ndim + 1 and val.size(0) == 1:
            val = val.squeeze(0)
        if ep is not None and param in sharded:
            total_e = ep.group.size() * target_view.size(0)
            if val.ndim != target_view.ndim or val.size(0) != total_e:
                raise ValueError(
                    f"Incompatible expert tensor {name}: expected dim0={total_e}, got {tuple(val.shape)}"
                )
            val = val.narrow(
                0, ep.group.rank() * target_view.size(0), target_view.size(0)
            )
        if (
            tuple(val.shape) != tuple(target_view.shape)
            or not torch.isfinite(val).all()
        ):
            raise ValueError(
                f"Incompatible or nonfinite tensor {name}: got {tuple(val.shape)}, expected {tuple(target_view.shape)}"
            )
        if b_scale != 1.0 and ".lora_B" in name:
            val = val.float() * b_scale
        val_dev = val.to(device=param.device, dtype=param.dtype)
        staged_weights.append((name, param, val_dev))

        if restore_optimizer and step > 0:
            raw_entry: dict[str, torch.Tensor] = {}
            for field in _MOMENT_FIELDS:
                src = loom_moments[field].get(name)
                if src is None:
                    continue
                if src.ndim == target_view.ndim + 1 and src.size(0) == 1:
                    src = src.squeeze(0)
                if ep is not None and param in sharded:
                    src = src.narrow(
                        0, ep.group.rank() * target_view.size(0), target_view.size(0)
                    )
                if (
                    tuple(src.shape) != tuple(target_view.shape)
                    or not torch.isfinite(src).all()
                ):
                    raise ValueError(
                        f"Incompatible or nonfinite optimizer tensor {name}.{field}: {tuple(src.shape)}"
                    )
                raw_entry[field] = src
            if "exp_avg" not in raw_entry or "exp_avg_sq" not in raw_entry:
                raise ValueError(
                    f"Incomplete Adam optimizer state for {name}: requires both exp_avg and exp_avg_sq"
                )
            # Pre-allocate all GPU optimizer buffers before agreement so OOM aborts cleanly.
            restored: dict[str, Any] = {
                "step": torch.tensor(
                    float(step),
                    dtype=torch.float32,
                    device=_step_device(optimizer, param.device),
                )
            }
            for field in ("exp_avg", "exp_avg_sq"):
                buf = torch.zeros_like(param, dtype=torch.float32)
                _slice_to_rank(name, buf, rank).copy_(
                    raw_entry[field].to(device=param.device, dtype=torch.float32)
                )
                restored[field] = buf
            if is_master_adam:
                master_buf = torch.zeros_like(param, dtype=torch.float32)
                master_src = raw_entry.get("master", val_dev)
                _slice_to_rank(name, master_buf, rank).copy_(
                    master_src.to(device=param.device, dtype=torch.float32)
                )
                restored["master"] = master_buf
            staged_opt[param] = restored
    return staged_weights, staged_opt, step


@torch.no_grad()
def load_universal_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    named_params: Mapping[str, nn.Parameter],
    path: Path,
    slot: int,
    rank: int,
    train_attn: bool,
    train_mlp: bool,
    train_unembed: bool,
    restore_optimizer: bool,
    command_group: dist.ProcessGroup | None = None,
    expected_step: int | None = None,
) -> int:
    """Atomically stage and agree across all ranks, then commit HF PEFT or Miles v0.2.0 DCP."""
    staged_weights: list[tuple[str, nn.Parameter, torch.Tensor]] = []
    staged_opt: dict[nn.Parameter, dict[str, Any]] = {}
    step = 0
    local_error: str | None = None
    try:
        staged_weights, staged_opt, step = _stage_universal_checkpoint(
            model,
            optimizer,
            named_params=named_params,
            path=path,
            rank=rank,
            restore_optimizer=restore_optimizer,
        )
        if restore_optimizer and expected_step is not None and step != expected_step:
            raise ValueError(
                f"Optimizer step {step} does not match checkpoint metadata ({expected_step})"
            )
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"

    _agree_across_ranks(local_error, group=command_group)

    try:
        if _LoomAdapterSlot is not None and _LoomLoRAConfig is not None:
            _LoomAdapterSlot(model, slot).reset(
                _LoomLoRAConfig(
                    rank=rank,
                    train_attn=train_attn,
                    train_mlp=train_mlp,
                    train_unembed=train_unembed,
                ),
                optimizer,
            )
        else:
            for param in named_params.values():
                param.zero_()
                param.grad = None
                optimizer.state.pop(param, None)

        for name, param, val_dev in staged_weights:
            _slice_to_rank(name, param, rank).copy_(val_dev)
            param.grad = None

        for param, restored in staged_opt.items():
            optimizer.state[param] = restored
    except Exception as exc:
        raise BackendFailed(
            f"checkpoint commit failed after mutating live slot {slot}: {exc}"
        ) from exc

    return step
