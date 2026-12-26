"""Collective adapter capture, universal HF PEFT checkpoints, and async sampler publication."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal
import torch
import torch.distributed as dist
from tinker import LoraConfig

from spindle.control_plane.service import path_component
from spindle.errors import BackendFailed
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX, STAGING_PREFIX

from .contract import SamplerPublication
from .loom_hf_checkpoint import (
    HF_CHECKPOINT_FORMAT,
    HF_WEIGHTS_FILENAME,
    read_checkpoint,
    sglang_peft_bucket,
    sglang_peft_config,
    sglang_peft_config_from_weights,
    sglang_peft_tensors,
    write_checkpoint,
)
from .loom_sampler_publisher import (
    CapturedLoomSamplerSnapshot,
    StitchLoomSamplerPublisher,
)
from .stitch_adapters import (
    StitchControlTarget,
    adapters_root_from_env,
    adapters_volume_from_env,
)

if TYPE_CHECKING:
    from loom import Trainer

    from .loom_lora import Adapter


def has_loom_local_lora_export() -> bool:
    """True when Loom PR #166 rank-local LoRA iterators are available."""
    try:
        from loom.export import iter_local_lora_weights, lora_slot_metadata  # noqa: F401
    except ImportError:
        return False
    return True


def _stage_local_lora_weights(
    model: torch.nn.Module,
    *,
    slot: int,
    process_group: dist.ProcessGroup | None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Stream rank-owned LoRA tensors from GPU to CPU with zero EP all_gather."""
    from loom.export import iter_local_lora_weights, lora_slot_metadata

    meta = lora_slot_metadata(model, slot=slot)
    staged: dict[str, torch.Tensor] = {}
    needs_sync = False
    for bucket in iter_local_lora_weights(
        model,
        slot=slot,
        dtype=torch.bfloat16,
        preserve_live_scale=True,
        process_group=process_group,
    ):
        for name, tensor in sglang_peft_bucket(bucket):
            if tensor.is_cuda:
                staged[name] = tensor.detach().to("cpu", non_blocking=True)
                needs_sync = True
            else:
                staged[name] = tensor.detach().clone()
    if needs_sync:
        torch.cuda.current_stream().synchronize()
    return staged, meta


SUPPORTED_CHECKPOINT_FORMATS = frozenset(
    {HF_CHECKPOINT_FORMAT, "hf_peft_lora_v1", "miles_adapter_state"}
)


def base_weights_digest(hf_checkpoint: str | Path | None) -> str | None:
    """SHA-256 over the file hashes that a checked copy of the weights records."""
    if not hf_checkpoint:
        return None
    manifest = Path(hf_checkpoint, ".weights-manifest.json")
    if not manifest.is_file():
        return None
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _volume(variable: str) -> modal.Volume | None:
    name = os.environ.get(variable)
    return modal.Volume.from_name(name, version=2) if name else None


def _refresh_checkpoint(root: Path, target: Path, volume: modal.Volume | None) -> Path:
    if volume is not None:
        volume.reload()
    if target.resolve().parent.parent != root.resolve():
        raise ValueError("checkpoint path is outside configured storage")

    backup = target.with_name(f"{RETIRING_PREFIX}{target.name}")
    if backup.exists():
        if target.exists():
            shutil.rmtree(backup)
        else:
            backup.rename(target)
        if volume is not None:
            volume.commit()
    return backup


def _install_checkpoint(
    write: Callable[[Path], None],
    target: Path,
    backup: Path,
    overwrite: bool,
    volume: modal.Volume | None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=STAGING_PREFIX) as tmp:
        staged = Path(tmp) / "checkpoint"
        write(staged)
        if target.exists():
            if not overwrite:
                raise FileExistsError(f"checkpoint already exists: {target}")
            target.rename(backup)
        try:
            staged.rename(target)
            if volume is not None:
                volume.commit()
        except Exception:
            if not staged.exists():
                target.rename(staged)
            if backup.exists():
                backup.rename(target)
            raise
    if backup.exists():
        with suppress(OSError, modal.exception.Error):
            shutil.rmtree(backup)
            if volume is not None:
                volume.commit()


def validate_checkpoint_metadata(
    metadata: Mapping[str, Any],
    *,
    base_model: str,
    revision: str | None,
    lora_config: LoraConfig,
    restore_optimizer: bool,
    deployment_weights_digest: str | None = None,
    loom_revision: str | None = None,
    uses_shared_outer_expert_loras: bool | None = None,
) -> int | None:
    """Return the expected optimizer step when resuming a checkpoint that records one."""
    if metadata.get("schema_version") != 1:
        raise ValueError("not a supported Loom checkpoint schema")
    saved_backend = metadata.get("backend")
    if saved_backend is not None and saved_backend not in {"loom", "miles"}:
        raise ValueError(f"unsupported checkpoint backend: {saved_backend!r}")
    saved_format = metadata.get("checkpoint_format")
    if saved_format is not None and saved_format not in SUPPORTED_CHECKPOINT_FORMATS:
        raise ValueError(f"checkpoint format {saved_format!r} is not supported by Loom")
    if saved_format == "hf_peft_lora_v1" and restore_optimizer:
        raise ValueError("Loom 0.2.0 checkpoints support weights-only restore")
    if metadata.get("base_model") != base_model:
        raise ValueError("checkpoint base model does not match the deployment")
    saved_weights_rev = metadata.get("weights_revision")
    if (
        saved_backend == "loom"
        and saved_weights_rev is not None
        and revision is not None
        and saved_weights_rev != revision
    ):
        raise ValueError("checkpoint base model or revision does not match")
    saved_digest = metadata.get("base_weights_digest")
    if saved_digest is not None and saved_digest != deployment_weights_digest:
        if deployment_weights_digest is not None:
            raise ValueError(
                "checkpoint was trained on other base weights than the deployment "
                f"loaded: checkpoint {saved_digest}, deployment {deployment_weights_digest}"
            )
        print(
            f"spindle_checkpoint_base_weights_unchecked recorded={saved_digest}: "
            "the deployment's weights have no manifest, so base weights are unchecked",
            flush=True,
        )

    saved_lora = metadata.get("lora_config")
    if isinstance(saved_lora, Mapping):
        saved_type = saved_lora.get("lora_type")
        if saved_type is not None and saved_type != "canonical_lora":
            raise ValueError("checkpoint LoRA layout does not match the deployment")
        saved_shared = saved_lora.get("experts_shared_outer_loras")
        if (
            saved_shared is not None
            and uses_shared_outer_expert_loras is not None
            and bool(saved_shared) != uses_shared_outer_expert_loras
        ):
            raise ValueError("checkpoint LoRA layout does not match the deployment")
        saved_rank = saved_lora.get("rank")
        if saved_rank is not None and int(saved_rank) != lora_config.rank:
            raise ValueError(
                f"checkpoint LoRA rank ({saved_rank}) does not match model ({lora_config.rank})"
            )
        saved_alpha = saved_lora.get("alpha")
        if saved_alpha is not None and float(saved_alpha) != float(lora_config.rank):
            raise ValueError("checkpoint LoRA configuration does not match the model")
        for flag in ("train_attn", "train_mlp", "train_unembed"):
            saved_flag = saved_lora.get(flag)
            expected = getattr(lora_config, flag)
            if saved_flag is not None and bool(saved_flag) != expected:
                raise ValueError(
                    f"checkpoint LoRA target {flag}={saved_flag} does not match model ({expected})"
                )

    if restore_optimizer and metadata.get("has_optimizer") is False:
        raise ValueError("checkpoint does not include optimizer state")

    saved_loom_rev = metadata.get("loom_revision")
    if (
        saved_loom_rev is not None
        and loom_revision is not None
        and saved_loom_rev != loom_revision
    ):
        print(
            f"spindle_checkpoint_loom_revision_changed recorded={saved_loom_rev} "
            f"current={loom_revision}",
            flush=True,
        )
    if restore_optimizer and "optimizer_step" in metadata:
        return int(metadata["optimizer_step"])
    return None


class LoomSnapshots:
    def __init__(
        self,
        trainer: Trainer,
        *,
        checkpoint_dir: Path,
        base_model: str,
        revision: str | None,
        command_group: dist.ProcessGroup | None = None,
        sampler_group: dist.ProcessGroup | None = None,
        preset: str | None = None,
        hf_checkpoint: str | None = None,
        uses_shared_outer_expert_loras: bool | None = None,
        sampler_persistence_concurrency: int = 1,
        resolve_control: Callable[[], StitchControlTarget | None] | None = None,
        sync_factory: Callable[..., Any] | None = None,
    ) -> None:
        del sampler_persistence_concurrency
        self.trainer = trainer
        # The control plane expects the mount path even when the volume is a symlink.
        self.checkpoint_dir = Path(checkpoint_dir).absolute()
        self.base_model = base_model
        self.revision = revision
        self.preset = preset
        self.group = command_group
        self.sampler_group = sampler_group
        self.writer = self.group is None or dist.get_rank(self.group) == 0
        self._local_lora_export = has_loom_local_lora_export()
        self._capture_lock = threading.Lock()
        self.checkpoints: dict[str, tuple[Callable[[Path], None], Path]] = {}
        self.samplers: dict[str, CapturedLoomSamplerSnapshot] = {}
        self._resolve_control = resolve_control
        self._sync_factory = sync_factory
        self._sampler_publisher: StitchLoomSamplerPublisher | None = None
        if not self.writer:
            return
        self.volume = _volume("SPINDLE_CHECKPOINT_VOLUME")
        self.loom_revision = os.environ.get("SPINDLE_SOURCE_LOOM") or None
        self.base_weights_digest = base_weights_digest(hf_checkpoint)
        self.uses_shared_outer_expert_loras = uses_shared_outer_expert_loras
        self._checkpoint_pool = ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn")
        )

    def _get_sampler_publisher(self, adapters_root: str) -> StitchLoomSamplerPublisher:
        if self._sampler_publisher is None:
            adapters_vol_name = adapters_volume_from_env()
            adapters_volume = (
                modal.Volume.from_name(adapters_vol_name, version=2)
                if adapters_vol_name
                else None
            )
            pub_group = self.sampler_group if self._local_lora_export else None
            self._sampler_publisher = StitchLoomSamplerPublisher(
                adapters_root,
                commit_fn=(
                    adapters_volume.commit if adapters_volume is not None else None
                ),
                resolve_control=self._resolve_control,
                sync_factory=self._sync_factory,
                process_group=pub_group,
            )
        return self._sampler_publisher

    def _on_writer[T](self, prepare: Callable[[], T]) -> T:
        """Agree on the path or failure before any rank enters a Loom collective."""
        if self.group is None:
            return prepare()
        result: list[T | None] = [None]
        try:
            if self.writer:
                result[0] = prepare()
        finally:
            dist.broadcast_object_list(result, src=0, group=self.group)
        if result[0] is None:
            raise RuntimeError("rank zero failed to prepare the Loom snapshot")
        return result[0]

    def _store[T](self, captures: dict[str, T], capture_id: str, capture: T) -> None:
        with self._capture_lock:
            if capture_id in self.checkpoints or capture_id in self.samplers:
                raise ValueError(f"snapshot already exists: {capture_id}")
            captures[capture_id] = capture

    def capture_checkpoint(
        self,
        model_id: str,
        snapshot_id: str,
        adapter: Adapter,
        *,
        destination: str,
        include_optimizer: bool,
    ) -> None:
        target = (
            self.checkpoint_dir
            / path_component(destination, "checkpoint name")
            / path_component(model_id, "model ID")
        )

        snapshot = self.trainer.capture_adapter(
            slot=adapter.slot, optimizer_state=include_optimizer
        )
        if snapshot is None:
            return

        metadata: dict[str, Any] = {
            "schema_version": 1,
            "checkpoint_format": HF_CHECKPOINT_FORMAT,
            "backend": "loom",
            "loom_revision": self.loom_revision,
            "base_model": self.base_model,
            "weights_revision": self.revision,
            "preset": self.preset,
            "engine_definition_id": os.environ.get("SPINDLE_DEFINITION_ID") or None,
            "parameterization": {"type": "lora"},
            "lora_config": {
                **adapter.config.model_dump(),
                "lora_type": "canonical_lora",
                "alpha": float(adapter.config.rank),
                "experts_shared_outer_loras": self.uses_shared_outer_expert_loras,
            },
            "optimizer_step": adapter.step,
            "has_optimizer": include_optimizer,
        }
        if self.base_weights_digest is not None:
            metadata["base_weights_digest"] = self.base_weights_digest

        def write_all(staged: Path) -> None:
            self._checkpoint_pool.submit(
                write_checkpoint, staged, snapshot, metadata
            ).result()

        self._store(self.checkpoints, snapshot_id, (write_all, target))

    def persist_checkpoint(
        self, snapshot_id: str, destination: str, *, overwrite: bool = False
    ) -> str:
        if not self.writer:
            return ""
        with self._capture_lock:
            write_all, target = self.checkpoints.pop(snapshot_id)
        if target.parent.name != destination:
            raise ValueError("snapshot destination does not match its capture")
        backup = _refresh_checkpoint(self.checkpoint_dir, target, self.volume)
        _install_checkpoint(write_all, target, backup, overwrite, self.volume)
        return str(target)

    def _slot_layout(
        self, slot: int, *, optimizer_state: bool
    ) -> tuple[dict[str, Any], dict[str, torch.Size]]:
        # Derive the layout from the destination slot so files cannot switch its targets.
        template = self.trainer.capture_adapter(
            slot=slot, optimizer_state=optimizer_state
        )

        def layout() -> tuple[dict[str, Any], dict[str, torch.Size]]:
            assert template is not None
            tensors = template.weights | (template.optimizer_state or {})
            return template.config, {k: v.shape for k, v in tensors.items()}

        return self._on_writer(layout)

    def load_checkpoint(
        self,
        uri: str,
        adapter: Adapter,
        *,
        restore_optimizer: bool = False,
    ) -> int:
        # Loom is only installed on the trainer image.
        from loom import LoRASnapshot

        path = Path(uri)
        slot = adapter.slot

        def prepare_load() -> tuple[bool, int | None]:
            _refresh_checkpoint(self.checkpoint_dir, path, self.volume)
            meta_file = path / "metadata.json"
            step = None
            if meta_file.is_file():
                metadata = json.loads(meta_file.read_text(encoding="utf-8"))
                step = validate_checkpoint_metadata(
                    metadata,
                    base_model=self.base_model,
                    revision=self.revision,
                    lora_config=adapter.config,
                    restore_optimizer=restore_optimizer,
                    deployment_weights_digest=self.base_weights_digest,
                    loom_revision=self.loom_revision,
                    uses_shared_outer_expert_loras=self.uses_shared_outer_expert_loras,
                )
            elif restore_optimizer:
                raise ValueError(
                    "restoring optimizer state requires checkpoint metadata.json"
                )
            return not (path / HF_WEIGHTS_FILENAME).is_file(), step

        # All ranks share one mount. A second reload can hide files during another rank's read.
        miles, expected_step = self._on_writer(prepare_load)

        config, shapes = self._slot_layout(
            slot, optimizer_state=miles and restore_optimizer
        )
        snapshot = None
        try:
            weights, state, step = read_checkpoint(
                path,
                shapes,
                rank=adapter.config.rank,
                restore_optimizer=restore_optimizer,
                miles=miles,
            )
            if expected_step is not None and expected_step != step:
                raise ValueError(
                    f"Optimizer step {step} does not match checkpoint metadata ({expected_step})"
                )
            snapshot = LoRASnapshot(config, weights, state)
        finally:
            # No rank can enter Loom's collective restore if another failed to read its files.
            if self.group is not None:
                ready = torch.tensor(int(snapshot is not None))
                dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=self.group)
                if snapshot is not None and not ready.item():
                    raise ValueError(
                        "Another rank failed to read the adapter checkpoint"
                    )

        try:
            self.trainer.restore_adapter(snapshot, slot=slot)
        except ValueError:
            raise
        except Exception as exc:
            # Loom rejects the restore on every rank before writing any weights.
            if str(exc).startswith("Inconsistent adapter load request"):
                raise ValueError(
                    "Loom ranks could not agree on the checkpoint"
                ) from exc
            raise BackendFailed(
                f"Loom failed to restore adapter slot {slot}: {exc}"
            ) from exc
        return step

    def capture_sampler_snapshot(
        self,
        model_id: str,
        capture_id: str,
        requested_version: int,
        adapter: Adapter,
    ) -> SamplerPublication:
        adapters_root = str(adapters_root_from_env())
        if self._local_lora_export:
            weights, meta = _stage_local_lora_weights(
                self.trainer.model,
                slot=adapter.slot,
                process_group=self.group,
            )
            adapter_config = sglang_peft_config(
                meta,
                base_model=self.base_model,
                preset=self.preset,
                inference_mode=True,
            )
            capture = CapturedLoomSamplerSnapshot(
                model_id=model_id,
                base_model=self.base_model,
                preset=self.preset,
                rank=int(meta["rank"]),
                publish_version=requested_version,
                adapters_root=adapters_root,
                adapter_config=adapter_config,
                weights=weights,
            )
            self._store(self.samplers, capture_id, capture)
            return SamplerPublication(requested_version, self.base_model, adapter.step)

        snapshot = self.trainer.capture_adapter(slot=adapter.slot)
        if snapshot is not None:
            weights = sglang_peft_tensors(snapshot.weights)
            rank = int(snapshot.config["r"])
            adapter_config = sglang_peft_config_from_weights(
                weights,
                base_model=self.base_model,
                rank=rank,
                preset=self.preset,
                inference_mode=True,
            )
            capture = CapturedLoomSamplerSnapshot(
                model_id=model_id,
                base_model=self.base_model,
                preset=self.preset,
                rank=rank,
                publish_version=requested_version,
                adapters_root=adapters_root,
                adapter_config=adapter_config,
                weights=weights,
            )
            self._store(self.samplers, capture_id, capture)
        return SamplerPublication(requested_version, self.base_model, adapter.step)

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        if not self._local_lora_export and not self.writer:
            return
        with self._capture_lock:
            snapshot = self.samplers.pop(capture_id)
        self._get_sampler_publisher(snapshot.adapters_root).publish(snapshot)

    def close(self) -> None:
        if self._sampler_publisher is not None:
            self._sampler_publisher.close()
        if self.writer:
            self._checkpoint_pool.shutdown(wait=True, cancel_futures=True)
        with self._capture_lock:
            self.checkpoints.clear()
            self.samplers.clear()
