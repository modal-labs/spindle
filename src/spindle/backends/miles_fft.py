from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from tinker import AdamParams, ForwardBackwardOutput, OptimStepResponse

from spindle.engine.spmd import DistributedExecutor
from spindle.errors import BackendFailed
from spindle.inference.fft_bulletin import FFTSnapshotBulletin

from .contract import Backend, ForwardBatch, ModelSpec, SamplerPublication
from .miles_config import MilesBackendConfig, parse_backend_config
from .miles_lora import (
    _adam_parameters,
    _commit_volume,
    _install_directory,
    _reload_volume,
)
from .miles_runtime.data import build_outputs, pad_slot_rows, prepare_batch
from .miles_runtime.profiling import StepPhaseTimer
from .miles_runtime.runtime import MilesRuntime

_SLOT = 0


class MilesFullBackend(Backend):
    """One full-parameter model trained by a Miles Megatron trainer group."""

    def __init__(
        self,
        config: MilesBackendConfig,
        *,
        checkpoint_dir: Path,
        capture_dir: Path,
        base_model: str,
        runtime: MilesRuntime | None = None,
    ) -> None:
        self.config = config
        self.base_model = base_model
        self.checkpoint_dir = checkpoint_dir
        self.capture_dir = capture_dir
        self.runtime = runtime if runtime is not None else MilesRuntime(config)
        self.model_id: str | None = None
        self.accumulating = False
        self.optimizer_step = 0
        self._trained = False
        self._published: tuple[int, int] | None = None
        self._sampler_captures: dict[str, tuple[int, int] | None] = {}
        self._checkpoint_captures: dict[str, dict[str, Any]] = {}
        self._timer = StepPhaseTimer()

    def accept_model(self, model_id: str, spec: ModelSpec) -> None:
        if spec.parameterization != "full" or spec.lora_config is not None:
            raise ValueError("this deployment trains full-parameter models")
        if spec.base_model != self.base_model:
            raise ValueError(
                f"base model {spec.base_model!r} does not match deployment "
                f"{self.base_model!r}"
            )
        if self.model_id == model_id:
            return
        if self.model_id is not None:
            raise ValueError(f"full-parameter trainer already hosts {self.model_id}")
        if self._trained:
            # The weights still hold the previous model's updates.
            raise BackendFailed("the trainer must restart before it hosts a new model")
        self.model_id = model_id
        self.accumulating = False
        self.optimizer_step = 0

    def forward_backward(
        self, batch: ForwardBatch
    ) -> tuple[ForwardBackwardOutput, ...]:
        if not batch.items:
            return ()
        for item in batch.items:
            self._require_model(item.model_id)
        step = self.optimizer_step
        with self._timer.phase("prepare_batch", step, model_id=self.model_id):
            prepared = prepare_batch(
                batch,
                {item.model_id: _SLOT for item in batch.items},
                sequence_alignment=self.config.sequence_alignment,
            )
        phase = "forward_only" if batch.forward_only else "forward_backward"
        with self._timer.phase(phase, step, model_id=self.model_id):
            raw_outputs = self.runtime.forward_backward(
                pad_slot_rows(prepared.slot_rows, self.config.data_parallel_size),
                loss_fn=str(batch.loss_fn),
                loss_fn_config=dict(batch.loss_fn_config),
                forward_only=batch.forward_only,
            )
        if not batch.forward_only:
            self.accumulating = True
            self._trained = True
        with self._timer.phase("build_outputs", step, model_id=self.model_id):
            return build_outputs(
                batch, prepared, raw_outputs[: len(prepared.slot_rows)]
            )

    def optim_step(
        self, model_ids: tuple[str, ...], adam: AdamParams
    ) -> tuple[OptimStepResponse, ...]:
        if not model_ids:
            return ()
        (model_id,) = set(model_ids)
        self._require_model(model_id)
        if not self.accumulating:
            raise ValueError(f"model {model_id} has no accumulated gradients")
        step = self.optimizer_step
        with self._timer.phase("optim_step", step, model_id=model_id):
            outcome = self.runtime.optim_step({_SLOT: _adam_parameters(adam)})[_SLOT]
        metrics = self._timer.metrics_for_step(step)
        self._timer.pop_step(step)
        self.accumulating = False
        successful = "grad_norm" in outcome
        if not successful and "skipped_nonfinite" not in outcome:
            raise BackendFailed(f"unexpected Miles optimizer outcome: {outcome}")
        self.optimizer_step += int(successful)
        metrics["update_successful:mean"] = float(successful)
        if successful:
            metrics["grad_norm:mean"] = float(outcome["grad_norm"])
        return (OptimStepResponse(metrics=metrics),)

    def capture_sampler_snapshot(
        self, model_id: str, capture_id: str, requested_version: int
    ) -> SamplerPublication:
        # FFT publications must be contiguous; the requested version can have gaps.
        del requested_version
        self._require_model(model_id)
        if self.accumulating:
            raise ValueError("cannot publish with accumulated gradients")
        bulletin_root = os.environ["SPINDLE_BULLETIN_ROOT"]
        current = FFTSnapshotBulletin(bulletin_root).read_latest(model_id)
        current_version = current.version if current is not None else 0
        if self._published == (current_version, self.optimizer_step):
            self._sampler_captures[capture_id] = None
            return SamplerPublication(
                publish_version=current_version,
                base_model=self.base_model,
                optimizer_step=self.optimizer_step,
            )
        publish_version = current_version + 1
        started = time.perf_counter()
        results = self.runtime.execute(
            "capture_full_sampler_snapshot",
            capture_id=capture_id,
            model_id=model_id,
            publish_version=publish_version,
            optimizer_step=self.optimizer_step,
            base_model=self.base_model,
            bulletin_root=bulletin_root,
            definition_revision=os.environ.get("SPINDLE_DEFINITION_REVISION"),
        )
        print(
            json.dumps(
                {
                    "event": "spindle_fft_capture",
                    "version": publish_version,
                    "seconds": round(time.perf_counter() - started, 3),
                    **(results[0] or {}),
                }
            ),
            flush=True,
        )
        self._sampler_captures[capture_id] = (publish_version, self.optimizer_step)
        return SamplerPublication(
            publish_version=publish_version,
            base_model=self.base_model,
            optimizer_step=self.optimizer_step,
        )

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        published = self._sampler_captures.pop(capture_id)
        if published is None:
            return
        self.runtime.execute(
            "publish_full_sampler_snapshot",
            capture_id=capture_id,
            bulletin_root=os.environ["SPINDLE_BULLETIN_ROOT"],
            bulletin_volume=os.environ["SPINDLE_BULLETIN_VOLUME"],
        )
        self._published = published

    def capture_checkpoint(
        self,
        model_id: str,
        snapshot_id: str,
        *,
        destination: str,
        include_optimizer: bool,
    ) -> None:
        self._require_model(model_id)
        if snapshot_id in self._checkpoint_captures:
            raise ValueError(f"checkpoint snapshot already exists: {snapshot_id}")
        path = self.capture_dir / "checkpoints" / snapshot_id
        self.runtime.execute(
            "save_full_checkpoint", path=str(path), include_optimizer=include_optimizer
        )
        metadata = {
            "schema_version": 1,
            "backend": "miles",
            "base_model": self.base_model,
            "engine_definition_id": os.environ.get("SPINDLE_DEFINITION_ID"),
            "parameterization": {"type": "full"},
            "lora_config": None,
            "optimizer_step": self.optimizer_step,
            "has_optimizer": include_optimizer,
            "topology": self._topology(),
        }
        (path / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))
        self._checkpoint_captures[snapshot_id] = {
            "model_id": model_id,
            "destination": destination,
            "path": path,
        }

    def persist_checkpoint(
        self, snapshot_id: str, destination: str, *, overwrite: bool = False
    ) -> str:
        capture = self._checkpoint_captures.pop(snapshot_id)
        try:
            if capture["destination"] != destination:
                raise ValueError("snapshot destination does not match its capture")
            target = self.checkpoint_dir / destination / capture["model_id"]
            _install_directory(capture["path"], target, overwrite=overwrite)
            _commit_volume(os.environ.get("SPINDLE_CHECKPOINT_VOLUME"))
            return str(target)
        finally:
            shutil.rmtree(capture["path"], ignore_errors=True)

    def load_checkpoint(
        self, model_id: str, uri: str, *, restore_optimizer: bool = False
    ) -> None:
        self._require_model(model_id)
        _reload_volume(os.environ.get("SPINDLE_CHECKPOINT_VOLUME"))
        try:
            metadata = json.loads((Path(uri) / "metadata.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid checkpoint: {uri}") from exc
        if (
            metadata.get("backend") != "miles"
            or metadata.get("parameterization") != {"type": "full"}
            or metadata.get("base_model") != self.base_model
        ):
            raise ValueError("checkpoint does not match this deployment's model")
        if not restore_optimizer:
            raise ValueError(
                "full-parameter Miles checkpoints load only with optimizer state"
            )
        if restore_optimizer and not metadata.get("has_optimizer"):
            raise ValueError("checkpoint does not include optimizer state")
        if restore_optimizer and metadata.get("topology") != self._topology():
            raise ValueError("checkpoint topology does not match the deployment")
        self.runtime.execute(
            "load_full_checkpoint", path=uri, restore_optimizer=restore_optimizer
        )
        self.accumulating = False
        self.optimizer_step = int(metadata.get("optimizer_step", 0))
        self._trained = True
        self._published = None

    def unload_model(self, model_id: str) -> None:
        if self.model_id != model_id:
            return
        self.model_id = None
        self.accumulating = False
        self._published = None
        self._sampler_captures.clear()
        self.runtime.execute("reset_sampler_snapshots")

    def close(self) -> None:
        self.runtime.close()

    def _topology(self) -> dict[str, int]:
        return {
            "world_size": self.config.world_size,
            "context_parallel_size": self.config.context_parallel_size,
            "expert_model_parallel_size": self.config.expert_model_parallel_size,
        }

    def _require_model(self, model_id: str) -> None:
        if self.model_id != model_id:
            raise KeyError(f"unknown model: {model_id}")


def build_executor() -> DistributedExecutor:
    config, checkpoint_dir, capture_dir = parse_backend_config(
        json.loads(os.environ["SPINDLE_BACKEND_CONFIG"])
    )
    return DistributedExecutor(
        MilesFullBackend(
            config,
            checkpoint_dir=checkpoint_dir,
            capture_dir=capture_dir,
            base_model=os.environ["SPINDLE_BASE_MODEL"],
        )
    )
