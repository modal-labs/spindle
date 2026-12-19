"""Collective adapter capture and rank-zero checkpoint and sampler publication."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Protocol, cast

import modal
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from stitch.types import VersionRef
from tinker import LoraConfig

from spindle.control_plane.service import path_component
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX, STAGING_PREFIX

from .contract import SamplerPublication
from .loom_config import INKLING_REPO, inkling_sampler_target


class _AdapterIO(Protocol):
    def save_adapter(
        self, directory: Path, /, *, slot: int, optimizer_state: bool
    ) -> None: ...

    def load_adapter(
        self, directory: str, /, *, slot: int, optimizer_state: bool
    ) -> None: ...


def _prepare_sampler_files(directory: Path, base_model: str) -> None:
    """Loom already exports PEFT for dense adapters. Repackage routed factors for SGLang."""
    if base_model == INKLING_REPO:
        path = directory / "adapter_config.json"
        config = json.loads(path.read_text())
        config["target_modules"] = [
            inkling_sampler_target(name) for name in config["target_modules"]
        ]
        path.write_text(json.dumps(config))
        return
    config_file = directory / "loom_adapter_config.json"
    if not config_file.is_file():
        return
    config = json.loads(config_file.read_text())
    axes = config.pop("expert_axis")
    config.pop("format")
    weights = {}
    for key, tensor in load_file(directory / "loom_adapter.safetensors").items():
        if ".experts." in key:
            _, projection, factor, _ = key.rsplit(".", 3)
            # SGLang represents a shared outer factor with one expert row.
            if axes[projection][factor] is None:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim != 3:
                raise ValueError(f"invalid Loom expert factor: {key}")
        weights[f"base_model.model.{key}"] = tensor
    config.update(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        bias="none",
        lora_dropout=0.0,
        target_modules=sorted(
            {name.removeprefix("experts.") for name in config["target_modules"]}
        ),
    )
    save_file(
        weights, directory / "adapter_model.safetensors", metadata={"format": "pt"}
    )
    (directory / "adapter_config.json").write_text(json.dumps(config))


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
    source: Path,
    target: Path,
    backup: Path,
    overwrite: bool,
    volume: modal.Volume | None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=STAGING_PREFIX) as tmp:
        staged = Path(tmp) / "checkpoint"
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


class LoomSnapshots:
    def __init__(
        self,
        trainer: _AdapterIO,
        *,
        checkpoint_dir: Path,
        base_model: str,
        revision: str | None,
        command_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.trainer = trainer
        # The control plane expects the mount path even when the volume is a symlink.
        self.checkpoint_dir = Path(checkpoint_dir).absolute()
        self.base_model = base_model
        self.revision = revision
        self.group = command_group
        self.writer = self.group is None or dist.get_rank(self.group) == 0
        self.volume = _volume("SPINDLE_CHECKPOINT_VOLUME")
        self.checkpoints: dict[str, tuple[Path, Path]] = {}
        self.samplers: dict[str, tuple[Path, VersionRef]] = {}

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

    def _capture(
        self,
        capture_id: str,
        slot: int,
        optimizer: bool,
        metadata: dict[str, object] | None = None,
    ) -> Path:
        def allocate() -> Path:
            if capture_id in self.checkpoints or capture_id in self.samplers:
                raise ValueError(f"snapshot already exists: {capture_id}")
            return Path(tempfile.mkdtemp(prefix="spindle-loom-"))

        path = self._on_writer(allocate)
        try:
            self.trainer.save_adapter(path, slot=slot, optimizer_state=optimizer)
            if self.writer and metadata is not None:
                (path / "metadata.json").write_text(json.dumps(metadata))
        except Exception:
            if self.writer:
                shutil.rmtree(path, ignore_errors=True)
            raise
        return path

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
        metadata: dict[str, object] = {
            "schema_version": 1,
            "backend": "loom",
            "base_model": self.base_model,
            "weights_revision": self.revision,
            "engine_definition_id": os.environ.get(
                "SPINDLE_DEFINITION_ID", self.base_model
            ),
            "parameterization": {"type": "lora"},
            "lora_config": lora_config.model_dump(),
            "optimizer_step": optimizer_step,
            "has_optimizer": include_optimizer,
        }
        path = self._capture(snapshot_id, slot, include_optimizer, metadata)
        if self.writer:
            self.checkpoints[snapshot_id] = path, target

    def persist_checkpoint(
        self, snapshot_id: str, destination: str, *, overwrite: bool = False
    ) -> str:
        if not self.writer:
            return ""
        path, target = self.checkpoints.pop(snapshot_id)
        try:
            if target.parent.name != destination:
                raise ValueError("snapshot destination does not match its capture")
            backup = _refresh_checkpoint(self.checkpoint_dir, target, self.volume)
            _install_checkpoint(path, target, backup, overwrite, self.volume)
            return str(target)
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def load_checkpoint(
        self,
        uri: str,
        *,
        slot: int,
        lora_config: LoraConfig,
        restore_optimizer: bool = False,
    ) -> int:
        def validate() -> int:
            path = Path(uri)
            _refresh_checkpoint(self.checkpoint_dir, path, self.volume)
            metadata = json.loads((path / "metadata.json").read_text())
            if metadata.get("backend") != "loom" or metadata.get("schema_version") != 1:
                raise ValueError("not a supported Loom checkpoint")
            if (metadata["base_model"], metadata["weights_revision"]) != (
                self.base_model,
                self.revision,
            ):
                raise ValueError("checkpoint base model or revision does not match")
            saved = LoraConfig.model_validate(metadata["lora_config"])
            if saved.model_dump(exclude={"seed"}) != lora_config.model_dump(
                exclude={"seed"}
            ):
                raise ValueError("checkpoint LoRA configuration does not match")
            if restore_optimizer and not metadata["has_optimizer"]:
                raise ValueError("checkpoint does not include optimizer state")
            return int(metadata["optimizer_step"]) if restore_optimizer else 0

        step = self._on_writer(validate)
        self.trainer.load_adapter(uri, slot=slot, optimizer_state=restore_optimizer)
        return step

    def capture_sampler_snapshot(
        self,
        model_id: str,
        capture_id: str,
        requested_version: int,
        *,
        slot: int,
        optimizer_step: int,
    ) -> SamplerPublication:
        ref = VersionRef(model_id, requested_version)
        path = self._capture(capture_id, slot, False)
        if self.writer:
            self.samplers[capture_id] = path, ref
        return SamplerPublication(requested_version, self.base_model, optimizer_step)

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        if not self.writer:
            return
        path, ref = self.samplers.pop(capture_id)
        try:
            _prepare_sampler_files(path, self.base_model)
            volume = _volume("SPINDLE_BULLETIN_VOLUME")
            bulletin = SnapshotBulletin(
                os.environ["SPINDLE_BULLETIN_ROOT"],
                commit=volume.commit if volume is not None else None,
            )
            bulletin.publish(ref, path)
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def close(self) -> None:
        for path, _ in (*self.checkpoints.values(), *self.samplers.values()):
            shutil.rmtree(path, ignore_errors=True)
        self.checkpoints.clear()
        self.samplers.clear()
