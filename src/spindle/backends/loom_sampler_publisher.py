"""Off-GIL subprocess sampler snapshot publishing and coalesced volume commits for Loom."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import modal
import torch
import torch.distributed as dist
from safetensors.torch import save
from stitch.types import VersionRef
from torch import nn
from torch.distributed.tensor import DTensor

from spindle.inference.bulletin import SnapshotBulletin

from .loom_config import INKLING_REPO, inkling_sampler_target

try:
    # Loom is GPU-only and absent on CPU unit test hosts.
    from loom.checkpoint import _slot_weights as _loom_slot_weights
    from loom.layers import LoRALinear as _LoomLoRALinear
    from loom.layers.expert_lora import ExpertLoRA as _LoomExpertLoRA
    from loom.parallelism import expert_shards as _loom_expert_shards
except ImportError:
    _loom_slot_weights = None
    _LoomLoRALinear = None
    _LoomExpertLoRA = None
    _loom_expert_shards = None


def slot_named_tensors(
    model: nn.Module, slot: int, *, active_only: bool = False
) -> dict[str, nn.Parameter]:
    """Collect canonical name -> Parameter for one Loom adapter slot."""
    assert (
        _loom_slot_weights is not None
        and _LoomLoRALinear is not None
        and _LoomExpertLoRA is not None
    )
    layers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, _LoomLoRALinear)
    }
    experts = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, _LoomExpertLoRA) and name.endswith(".expert_lora")
    }
    if not (layers or experts):
        raise RuntimeError(f"Model {type(model).__name__} has no Loom adapter layers")
    if active_only:
        layers = {
            name: layer
            for name, layer in layers.items()
            if layer.adapter_for_slot(slot).rank > 0
        }
        experts = {
            name: expert
            for name, expert in experts.items()
            if expert.adapter_for_slot(slot).rank > 0
        }
    return dict(_loom_slot_weights(layers, experts, slot))


def gdn_dims(model: nn.Module) -> tuple[int | None, int | None]:
    backbone = getattr(model, "backbone", None)
    cfg = getattr(backbone, "config", None)
    if cfg is None:
        return None, None
    k_heads = getattr(cfg, "linear_num_key_heads", None)
    k_dim = getattr(cfg, "linear_key_head_dim", None)
    v_heads = getattr(cfg, "linear_num_value_heads", None)
    v_dim = getattr(cfg, "linear_value_head_dim", None)
    qk = (
        int(k_heads) * int(k_dim) if k_heads is not None and k_dim is not None else None
    )
    v = int(v_heads) * int(v_dim) if v_heads is not None and v_dim is not None else None
    return qk, v


def _slice_to_rank(key: str, tensor: torch.Tensor, rank: int) -> torch.Tensor:
    axis = -2 if ".lora_A" in key else -1
    if tensor.size(axis) == rank:
        return tensor
    return tensor.narrow(axis, 0, rank)


def _split_gdn_qkv(
    state: dict[str, torch.Tensor], *, qk_dim: int | None, v_dim: int | None
) -> dict[str, torch.Tensor]:
    out = dict(state)
    for a_key in tuple(out):
        if ".linear_attn.in_proj_qkv.lora_A.weight" not in a_key:
            continue
        b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
        if b_key not in out:
            continue
        qkv_a = out.pop(a_key)
        qkv_b = out.pop(b_key)
        if qk_dim is not None and v_dim is not None:
            qk, v = qk_dim, v_dim
        else:
            z_b_key = b_key.replace(".in_proj_qkv.", ".in_proj_z.")
            if z_b_key not in out:
                raise ValueError(f"Cannot infer GDN Q/K/V split sizes for {b_key}")
            v = int(out[z_b_key].size(0))
            qk_total = int(qkv_b.size(0)) - v
            if qk_total <= 0 or qk_total % 2:
                raise ValueError(f"Invalid GDN qkv shape for {b_key}: {qkv_b.shape}")
            qk = qk_total // 2
        for part, b_piece in zip("qkv", qkv_b.split((qk, qk, v), dim=0), strict=True):
            out[a_key.replace("in_proj_qkv", f"in_proj_{part}")] = qkv_a.clone()
            out[b_key.replace("in_proj_qkv", f"in_proj_{part}")] = b_piece.clone()
    return out


@dataclass(frozen=True)
class PackedSamplerBuffers:
    """Detached CPU buffers from one batched EP all-gather + one replicated D2H."""

    replicated_buf: torch.Tensor | None
    replicated_specs: tuple[tuple[str, int, int, tuple[int, ...]], ...]
    ep_buf: torch.Tensor | None  # [ep_size, total_ep_numel] on CPU
    ep_specs: tuple[tuple[str, int, int, tuple[int, ...]], ...]
    gdn_qk_dim: int | None
    gdn_v_dim: int | None


@dataclass(frozen=True)
class CapturedLoomSamplerSnapshot:
    """Detached CPU PEFT snapshot ready to serialize and write once onto SnapshotBulletin."""

    model_id: str
    base_model: str
    rank: int
    publish_version: int
    bulletin_root: str
    bulletin_volume: str
    writer: bool
    packed: PackedSamplerBuffers | None


def capture_sampler_snapshot(
    model: nn.Module,
    *,
    base_model: str,
    slot: int,
    model_id: str,
    publish_version: int,
    rank: int,
    bulletin_root: str,
    bulletin_volume: str,
) -> CapturedLoomSamplerSnapshot:
    """Capture one LoRA slot with 1 batched EP all-gather and 1-2 flat D2H transfers."""
    is_writer = (not dist.is_initialized()) or dist.get_rank() == 0
    ep = getattr(model, "expert_parallel", None)
    sharded: set[nn.Parameter] = (
        _loom_expert_shards(model)
        if ep is not None and _loom_expert_shards is not None
        else set()
    )

    named = slot_named_tensors(model, slot, active_only=True)
    rep_flats: list[torch.Tensor] = []
    rep_specs: list[tuple[str, int, int, tuple[int, ...]]] = []
    rep_offset = 0

    ep_flats: list[torch.Tensor] = []
    ep_specs: list[tuple[str, int, int, tuple[int, ...]]] = []
    ep_offset = 0

    for name in sorted(named):
        param = named[name]
        value: torch.Tensor = param.detach()
        if isinstance(value, DTensor):
            value = value.bfloat16().full_tensor()
        # Slice to active rank before EP all-gather or D2H to avoid moving padded zeros.
        value = _slice_to_rank(name, value, rank)
        if ep is not None and param in sharded:
            bf16 = value.to(dtype=torch.bfloat16).contiguous()
            numel = int(bf16.numel())
            ep_flats.append(bf16.reshape(-1))
            ep_specs.append((name, ep_offset, numel, tuple(bf16.shape)))
            ep_offset += numel
        elif is_writer:
            bf16 = value.to(dtype=torch.bfloat16).contiguous()
            numel = int(bf16.numel())
            rep_flats.append(bf16.reshape(-1))
            rep_specs.append((name, rep_offset, numel, tuple(bf16.shape)))
            rep_offset += numel

    ep_buf_cpu: torch.Tensor | None = None
    if ep is not None and ep_flats:
        local_ep = torch.cat(ep_flats)
        full_ep = local_ep.new_empty((ep.group.size(), local_ep.numel()))
        dist.all_gather_into_tensor(full_ep, local_ep, group=ep.group)
        if is_writer:
            ep_buf_cpu = full_ep.to(device="cpu", copy=True)

    if not is_writer:
        return CapturedLoomSamplerSnapshot(
            model_id=model_id,
            base_model=base_model,
            rank=rank,
            publish_version=publish_version,
            bulletin_root=bulletin_root,
            bulletin_volume=bulletin_volume,
            writer=False,
            packed=None,
        )

    rep_buf_cpu: torch.Tensor | None = None
    if rep_flats:
        rep_buf_cpu = torch.cat(rep_flats).to(device="cpu", copy=True)

    qk_dim, v_dim = gdn_dims(model)
    return CapturedLoomSamplerSnapshot(
        model_id=model_id,
        base_model=base_model,
        rank=rank,
        publish_version=publish_version,
        bulletin_root=bulletin_root,
        bulletin_volume=bulletin_volume,
        writer=True,
        packed=PackedSamplerBuffers(
            replicated_buf=rep_buf_cpu,
            replicated_specs=tuple(rep_specs),
            ep_buf=ep_buf_cpu,
            ep_specs=tuple(ep_specs),
            gdn_qk_dim=qk_dim,
            gdn_v_dim=v_dim,
        ),
    )


def _unpack_sampler_weights(
    packed: PackedSamplerBuffers,
) -> dict[str, torch.Tensor]:
    raw: dict[str, torch.Tensor] = {}
    if packed.replicated_buf is not None:
        buf = packed.replicated_buf
        for name, offset, numel, shape in packed.replicated_specs:
            tensor = buf[offset : offset + numel].view(shape).clone()
            if ".experts." in name and tensor.ndim == 2:
                # SGLang shared-outer expert LoRA expects a leading expert axis of size 1.
                tensor = tensor.unsqueeze(0)
            raw[name] = tensor
    if packed.ep_buf is not None:
        buf = packed.ep_buf
        ep_size = int(buf.size(0))
        for name, offset, numel, local_shape in packed.ep_specs:
            tensor = (
                buf[:, offset : offset + numel]
                .contiguous()
                .view(ep_size * local_shape[0], *local_shape[1:])
            )
            raw[name] = tensor
    return _split_gdn_qkv(raw, qk_dim=packed.gdn_qk_dim, v_dim=packed.gdn_v_dim)


def publish_sampler_snapshot(
    snapshot: CapturedLoomSamplerSnapshot,
    *,
    commit: Callable[[], None] | None = None,
) -> bool:
    """Serialize PEFT payloads in memory and write once directly to SnapshotBulletin."""
    if not snapshot.writer or snapshot.packed is None:
        return False

    commit_fn = commit
    if commit_fn is None and snapshot.bulletin_volume:
        commit_fn = modal.Volume.from_name(snapshot.bulletin_volume, version=2).commit

    split_weights = _unpack_sampler_weights(snapshot.packed)
    peft_weights = {
        (
            name if name.startswith("base_model.model.") else f"base_model.model.{name}"
        ): split_weights[name]
        for name in sorted(split_weights)
    }
    target_modules = sorted(
        {
            name.removesuffix(".lora_A.weight")
            .removesuffix(".lora_B.weight")
            .rsplit(".", 1)[-1]
            for name in split_weights
        }
    )
    if snapshot.base_model == INKLING_REPO:
        target_modules = [inkling_sampler_target(name) for name in target_modules]
    adapter_config = {
        "base_model_name_or_path": snapshot.base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": snapshot.rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": snapshot.rank,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }

    safetensors_bytes = save(peft_weights, metadata={"format": "pt"})
    config_bytes = json.dumps(
        adapter_config, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")

    board = SnapshotBulletin(Path(snapshot.bulletin_root), commit=commit_fn)
    return board.publish_bytes(
        VersionRef(snapshot.model_id, snapshot.publish_version),
        {
            "adapter_model.safetensors": safetensors_bytes,
            "adapter_config.json": config_bytes,
        },
    )


class CoalescedCommitter:
    """Coalesce concurrent volume commits while guaranteeing each caller's write is committed."""

    def __init__(self, commit_fn: Callable[[], None]) -> None:
        self._commit_fn = commit_fn
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._requested_epoch = 0
        self._committed_epoch = 0
        self._committing = False
        self._failed_epoch = 0
        self._failed_error: BaseException | None = None

    def commit(self) -> None:
        with self._cond:
            self._requested_epoch += 1
            my_epoch = self._requested_epoch
            while self._committed_epoch < my_epoch:
                if not self._committing:
                    self._committing = True
                    target_epoch = self._requested_epoch
                    self._cond.release()
                    error: BaseException | None = None
                    try:
                        self._commit_fn()
                    except BaseException as exc:
                        error = exc
                    finally:
                        self._cond.acquire()
                        self._committing = False
                        if error is None:
                            self._committed_epoch = target_epoch
                            self._failed_error = None
                        else:
                            self._failed_epoch = target_epoch
                            self._failed_error = error
                        self._cond.notify_all()
                    if error is not None:
                        raise error
                    return
                self._cond.wait()
                if (
                    self._failed_error is not None
                    and self._committed_epoch < my_epoch <= self._failed_epoch
                ):
                    raise self._failed_error


@dataclass(frozen=True)
class _ShmBufferSpec:
    name: str
    shape: tuple[int, ...]
    nbytes: int


@dataclass(frozen=True)
class _ShmPublishPayload:
    model_id: str
    base_model: str
    rank: int
    publish_version: int
    bulletin_root: str
    replicated_shm: _ShmBufferSpec | None
    replicated_specs: tuple[tuple[str, int, int, tuple[int, ...]], ...]
    ep_shm: _ShmBufferSpec | None
    ep_specs: tuple[tuple[str, int, int, tuple[int, ...]], ...]
    gdn_qk_dim: int | None
    gdn_v_dim: int | None


def _tensor_to_shm(tensor: torch.Tensor) -> tuple[SharedMemory, _ShmBufferSpec]:
    raw = tensor.contiguous().view(torch.uint8).reshape(-1)
    nbytes = int(raw.numel())
    shm = SharedMemory(create=True, size=max(1, nbytes))
    try:
        if nbytes > 0:
            dst = torch.frombuffer(shm.buf, dtype=torch.uint8, count=nbytes)
            dst.copy_(raw)
        spec = _ShmBufferSpec(
            name=shm.name,
            shape=tuple(int(d) for d in tensor.shape),
            nbytes=nbytes,
        )
        return shm, spec
    except BaseException:
        shm.close()
        shm.unlink()
        raise


def _shm_to_bf16_tensor(spec: _ShmBufferSpec) -> tuple[SharedMemory, torch.Tensor]:
    shm = SharedMemory(name=spec.name)
    try:
        if spec.nbytes == 0:
            return shm, torch.empty(spec.shape, dtype=torch.bfloat16)
        raw = torch.frombuffer(shm.buf, dtype=torch.uint8, count=spec.nbytes)
        return shm, raw.view(torch.bfloat16).view(spec.shape)
    except BaseException:
        shm.close()
        raise


def _write_sampler_snapshot_from_shm(payload: _ShmPublishPayload) -> bool:
    opened: list[SharedMemory] = []
    rep_buf: torch.Tensor | None = None
    ep_buf: torch.Tensor | None = None
    snapshot: CapturedLoomSamplerSnapshot | None = None
    try:
        if payload.replicated_shm is not None:
            shm, rep_buf = _shm_to_bf16_tensor(payload.replicated_shm)
            opened.append(shm)
        if payload.ep_shm is not None:
            shm, ep_buf = _shm_to_bf16_tensor(payload.ep_shm)
            opened.append(shm)
        snapshot = CapturedLoomSamplerSnapshot(
            model_id=payload.model_id,
            base_model=payload.base_model,
            rank=payload.rank,
            publish_version=payload.publish_version,
            bulletin_root=payload.bulletin_root,
            bulletin_volume="",
            writer=True,
            packed=PackedSamplerBuffers(
                replicated_buf=rep_buf,
                replicated_specs=payload.replicated_specs,
                ep_buf=ep_buf,
                ep_specs=payload.ep_specs,
                gdn_qk_dim=payload.gdn_qk_dim,
                gdn_v_dim=payload.gdn_v_dim,
            ),
        )
        return publish_sampler_snapshot(snapshot, commit=None)
    finally:
        # Release tensor views before closing mmap-backed SharedMemory.
        snapshot = None
        rep_buf = None
        ep_buf = None
        for shm in opened:
            shm.close()


class SubprocessSamplerPublisher:
    """Publish Loom sampler snapshots off rank 0's GIL with coalesced volume commits."""

    def __init__(
        self,
        *,
        max_workers: int = 2,
        commit_fn: Callable[[], None] | None = None,
    ) -> None:
        self._max_workers = max(1, int(max_workers))
        self._committer = (
            CoalescedCommitter(commit_fn) if commit_fn is not None else None
        )
        self._lock = threading.Lock()
        self._pool: ProcessPoolExecutor | None = None
        self._closed = False

    def _executor(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._closed:
                raise RuntimeError("sampler publisher is closed")
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=self._max_workers,
                    mp_context=mp.get_context("spawn"),
                )
            return self._pool

    def publish(self, snapshot: CapturedLoomSamplerSnapshot) -> bool:
        if not snapshot.writer or snapshot.packed is None:
            return False
        packed = snapshot.packed
        owned_shm: list[SharedMemory] = []
        try:
            rep_spec: _ShmBufferSpec | None = None
            if packed.replicated_buf is not None:
                shm, rep_spec = _tensor_to_shm(packed.replicated_buf)
                owned_shm.append(shm)
            ep_spec: _ShmBufferSpec | None = None
            if packed.ep_buf is not None:
                shm, ep_spec = _tensor_to_shm(packed.ep_buf)
                owned_shm.append(shm)
            payload = _ShmPublishPayload(
                model_id=snapshot.model_id,
                base_model=snapshot.base_model,
                rank=snapshot.rank,
                publish_version=snapshot.publish_version,
                bulletin_root=snapshot.bulletin_root,
                replicated_shm=rep_spec,
                replicated_specs=packed.replicated_specs,
                ep_shm=ep_spec,
                ep_specs=packed.ep_specs,
                gdn_qk_dim=packed.gdn_qk_dim,
                gdn_v_dim=packed.gdn_v_dim,
            )
            future = self._executor().submit(_write_sampler_snapshot_from_shm, payload)
            changed = bool(future.result())
        finally:
            for shm in owned_shm:
                try:
                    shm.close()
                finally:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass
        # A retry can find the first attempt's local files after a failed volume commit.
        if self._committer is not None:
            self._committer.commit()
        return changed

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
