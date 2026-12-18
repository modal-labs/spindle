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
from typing import Any, Protocol, cast

import modal
import torch
import torch.distributed as dist
from tinker import LoraConfig
from torch import nn

from spindle.control_plane.service import path_component
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX, STAGING_PREFIX

from .contract import SamplerPublication
from .loom_hf_checkpoint import (
    HF_CHECKPOINT_FORMAT,
    LEGACY_LOOM_FORMAT,
    load_universal_checkpoint,
    stage_hf_peft_snapshot,
)
from .loom_sampler_publisher import (
    CapturedLoomSamplerSnapshot,
    SubprocessSamplerPublisher,
    capture_sampler_snapshot,
    gdn_dims,
    slot_named_tensors,
)

SUPPORTED_CHECKPOINT_FORMATS = frozenset(
    {HF_CHECKPOINT_FORMAT, LEGACY_LOOM_FORMAT, "miles_adapter_state"}
)


class _AdapterIO(Protocol):
    model: nn.Module

    @property
    def optimizer(self) -> torch.optim.Optimizer: ...

    def save_adapter(
        self, directory: Path, /, *, slot: int, optimizer_state: bool
    ) -> None: ...

    def load_adapter(
        self, directory: str, /, *, slot: int, optimizer_state: bool
    ) -> None: ...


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
    source: Path | Callable[[Path], None],
    target: Path,
    backup: Path,
    overwrite: bool,
    volume: modal.Volume | None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=STAGING_PREFIX) as tmp:
        staged = Path(tmp) / "checkpoint"
        if callable(source):
            source(staged)
        else:
            shutil.copytree(source, staged)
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
    is_writer: bool = True,
) -> int:
    """Validate Miles-consistent checkpoint metadata and return restored optimizer step."""
    if metadata.get("schema_version") != 1:
        raise ValueError("not a supported Loom checkpoint schema")
    saved_backend = metadata.get("backend")
    if saved_backend is not None and saved_backend not in {"loom", "miles"}:
        raise ValueError(f"unsupported checkpoint backend: {saved_backend!r}")
    saved_format = metadata.get("checkpoint_format")
    if saved_format is not None and saved_format not in SUPPORTED_CHECKPOINT_FORMATS:
        raise ValueError(f"checkpoint format {saved_format!r} is not supported by Loom")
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
        if is_writer:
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
        and is_writer
    ):
        print(
            f"spindle_checkpoint_loom_revision_changed recorded={saved_loom_rev} "
            f"current={loom_revision}",
            flush=True,
        )
    return int(metadata.get("optimizer_step", 0)) if restore_optimizer else 0


class LoomSnapshots:
    def __init__(
        self,
        trainer: _AdapterIO,
        *,
        checkpoint_dir: Path,
        base_model: str,
        revision: str | None,
        command_group: dist.ProcessGroup | None = None,
        preset: str | None = None,
        hf_checkpoint: str | None = None,
        topology: Mapping[str, int] | None = None,
        peft_target_modules: tuple[str, ...] = (),
        uses_shared_outer_expert_loras: bool | None = None,
        sampler_persistence_concurrency: int = 1,
    ) -> None:
        self.trainer = trainer
        # The control plane expects the mount path even when the volume is a symlink.
        self.checkpoint_dir = Path(checkpoint_dir).absolute()
        self.base_model = base_model
        self.revision = revision
        self.preset = preset
        self.group = command_group
        self.writer = self.group is None or dist.get_rank(self.group) == 0
        self.volume = _volume("SPINDLE_CHECKPOINT_VOLUME")
        self.bulletin_volume_name = os.environ.get("SPINDLE_BULLETIN_VOLUME", "")
        bulletin_volume = _volume("SPINDLE_BULLETIN_VOLUME")
        self.loom_revision = os.environ.get("SPINDLE_SOURCE_LOOM") or None
        self.base_weights_digest = base_weights_digest(hf_checkpoint)
        self.topology = dict(topology) if topology is not None else {}
        self.peft_target_modules = tuple(peft_target_modules)
        self.uses_shared_outer_expert_loras = uses_shared_outer_expert_loras
        self._capture_lock = threading.Lock()
        self.checkpoints: dict[str, tuple[Callable[[Path], None], Path]] = {}
        self.samplers: dict[str, CapturedLoomSamplerSnapshot] = {}
        self._checkpoint_pool = (
            ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            if self.writer
            else None
        )
        self._sampler_publisher = SubprocessSamplerPublisher(
            max_workers=max(1, min(4, int(sampler_persistence_concurrency))),
            commit_fn=bulletin_volume.commit if bulletin_volume is not None else None,
        )

    def _on_writer[T](self, prepare: Callable[[], T]) -> T:
        """Agree on the path or failure before any rank enters a Loom collective."""
        if self.group is None:
            return prepare()
        result: list[object] = [None]
        try:
            if self.writer:
                result[0] = prepare()
        finally:
            dist.broadcast_object_list(result, src=0, group=self.group)
        if result[0] is None:
            raise RuntimeError("rank zero failed to prepare the Loom snapshot")
        return cast(T, result[0])

    def capture_checkpoint(
        self,
        model_id: str,
        snapshot_id: str,
        *,
        slot: int,
        lora_config: LoraConfig,
        optimizer_step: int,
        destination: str,
        include_optimizer: bool,
    ) -> None:
        target = (
            self.checkpoint_dir
            / path_component(destination, "checkpoint name")
            / path_component(model_id, "model ID")
        )

        def check_unique() -> bool:
            with self._capture_lock:
                if snapshot_id in self.checkpoints or snapshot_id in self.samplers:
                    raise ValueError(f"snapshot already exists: {snapshot_id}")
            return True

        self._on_writer(check_unique)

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
                "lora_type": "canonical_lora",
                "rank": lora_config.rank,
                "alpha": float(lora_config.rank),
                "seed": lora_config.seed,
                "train_attn": lora_config.train_attn,
                "train_mlp": lora_config.train_mlp,
                "train_unembed": lora_config.train_unembed,
                "target_modules": list(self.peft_target_modules),
                "experts_shared_outer_loras": self.uses_shared_outer_expert_loras,
            },
            "optimizer_step": optimizer_step,
            "has_optimizer": include_optimizer,
            "topology": dict(self.topology),
        }
        if self.base_weights_digest is not None:
            metadata["base_weights_digest"] = self.base_weights_digest

        qk_dim, v_dim = gdn_dims(self.trainer.model)
        write_peft = stage_hf_peft_snapshot(
            self.trainer.model,
            self.trainer.optimizer if include_optimizer else None,
            named_params=slot_named_tensors(self.trainer.model, slot, active_only=True),
            base_model=self.base_model,
            rank=lora_config.rank,
            qk_dim=qk_dim,
            v_dim=v_dim,
        )
        if not self.writer or write_peft is None:
            return

        def write_all(staged: Path) -> None:
            assert self._checkpoint_pool is not None
            self._checkpoint_pool.submit(write_peft, staged).result()
            (staged / "metadata.json").write_text(
                json.dumps(metadata, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

        with self._capture_lock:
            self.checkpoints[snapshot_id] = (write_all, target)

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

    def load_checkpoint(
        self,
        uri: str,
        *,
        slot: int,
        lora_config: LoraConfig,
        restore_optimizer: bool = False,
    ) -> int:
        def prepare_load() -> tuple[bool, int | None]:
            path = Path(uri)
            _refresh_checkpoint(self.checkpoint_dir, path, self.volume)
            meta_file = path / "metadata.json"
            step = None
            if meta_file.is_file():
                metadata = json.loads(meta_file.read_text(encoding="utf-8"))
                validated_step = validate_checkpoint_metadata(
                    metadata,
                    base_model=self.base_model,
                    revision=self.revision,
                    lora_config=lora_config,
                    restore_optimizer=restore_optimizer,
                    deployment_weights_digest=self.base_weights_digest,
                    loom_revision=self.loom_revision,
                    uses_shared_outer_expert_loras=self.uses_shared_outer_expert_loras,
                    is_writer=self.writer,
                )
                if "optimizer_step" in metadata:
                    step = validated_step
            elif restore_optimizer:
                raise ValueError(
                    "restoring optimizer state requires checkpoint metadata.json"
                )
            is_legacy_native = (path / "loom_adapter.safetensors").is_file()
            return is_legacy_native, step

        is_legacy_native, meta_step = self._on_writer(prepare_load)
        # Reload the checkpoint volume on follower ranks so they observe rank 0's refreshed files.
        if not self.writer and self.volume is not None:
            self.volume.reload()
        if is_legacy_native:
            self.trainer.load_adapter(uri, slot=slot, optimizer_state=restore_optimizer)
            return meta_step or 0

        restored_step = load_universal_checkpoint(
            self.trainer.model,
            self.trainer.optimizer,
            named_params=slot_named_tensors(self.trainer.model, slot, active_only=True),
            path=Path(uri),
            slot=slot,
            rank=lora_config.rank,
            train_attn=lora_config.train_attn,
            train_mlp=lora_config.train_mlp,
            train_unembed=lora_config.train_unembed,
            restore_optimizer=restore_optimizer,
            command_group=self.group,
            expected_step=meta_step,
        )
        return restored_step if restore_optimizer else 0

    def capture_sampler_snapshot(
        self,
        model_id: str,
        capture_id: str,
        requested_version: int,
        *,
        slot: int,
        rank: int,
        optimizer_step: int,
    ) -> SamplerPublication:
        def check_unique() -> bool:
            with self._capture_lock:
                if capture_id in self.checkpoints or capture_id in self.samplers:
                    raise ValueError(f"snapshot already exists: {capture_id}")
            return True

        self._on_writer(check_unique)
        snapshot = capture_sampler_snapshot(
            self.trainer.model,
            base_model=self.base_model,
            slot=slot,
            model_id=model_id,
            publish_version=requested_version,
            rank=rank,
            bulletin_root=os.environ["SPINDLE_BULLETIN_ROOT"],
            bulletin_volume=self.bulletin_volume_name,
        )
        if self.writer and snapshot.writer:
            with self._capture_lock:
                self.samplers[capture_id] = snapshot
        return SamplerPublication(requested_version, self.base_model, optimizer_step)

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        if not self.writer:
            return
        with self._capture_lock:
            snapshot = self.samplers.pop(capture_id)
        self._sampler_publisher.publish(snapshot)

    def close(self) -> None:
        self._sampler_publisher.close()
        if self._checkpoint_pool is not None:
            self._checkpoint_pool.shutdown(wait=True, cancel_futures=True)
        with self._capture_lock:
            self.checkpoints.clear()
            self.samplers.clear()
