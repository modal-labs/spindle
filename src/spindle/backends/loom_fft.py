"""Full-parameter Loom backend with DCP checkpointing and Stitch v0.2.1 GpuDeltaSync."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any

import loom
import modal
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from loom.export import iter_local_weights
from loom.models import Model, build_model
from loom.train import ActivationCheckpointing
from loom.training_state import TrainingState
from stitch import GpuDeltaSync, ModeConflictError
from tinker import AdamParams, ForwardBackwardOutput, OptimStepResponse

from spindle.control_plane.service import path_component
from spindle.engine.spmd import DistributedExecutor, initialize_distributed_runtime
from spindle.errors import BackendFailed, EngineSaturated
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX, STAGING_PREFIX
from spindle.providers.modal.fft_pool import fft_versions_root

from . import loom_batch
from .contract import Backend, ForwardBatch, ModelSpec, SamplerPublication
from .fft_publication import StitchFFTControlTarget, resolve_fft_control_from_env
from .loom_config import QWEN_TEXT, LoomBackendConfig
from .loom_publication import base_weights_digest
from .loom_qwen_text import build_qwen_text

LOOM_FFT_CHECKPOINT_FORMAT = "loom_fft_dcp_v1"
_DCP_DIRNAME = "dcp"


def _volume(variable: str) -> modal.Volume | None:
    name = os.environ.get(variable)
    return modal.Volume.from_name(name, version=2) if name else None


def _barrier(group: dist.ProcessGroup | None) -> None:
    if group is not None:
        dist.barrier(group=group)


def _is_rank0(group: dist.ProcessGroup | None) -> bool:
    return group is None or dist.get_rank(group) == 0


def _dcp_kwargs(group: dist.ProcessGroup | None) -> dict[str, Any]:
    if group is not None:
        return {"process_group": group}
    if dist.is_initialized():
        return {}
    return {"no_dist": True}


class LoomFFTBackend(Backend):
    """Single-model full-parameter Loom backend using DCP checkpoints and Stitch GpuDeltaSync."""

    def __init__(
        self,
        model: Model,
        config: loom.TrainingConfig,
        *,
        base_model: str,
        checkpoint_dir: Path,
        hf_checkpoint: str,
        revision: str | None = None,
        command_group: dist.ProcessGroup | None = None,
        checkpoint_group: dist.ProcessGroup | None = None,
        sampler_group: dist.ProcessGroup | None = None,
        max_context_length: int | None = None,
        preset: str | None = None,
        resolve_control: Callable[[str], StitchFFTControlTarget | None] | None = None,
        sync_factory: Callable[..., Any] | None = None,
        bulletin_root: str | None = None,
        bulletin_volume: str | None = None,
    ) -> None:
        self.replica_group = None
        if config.parallelism.dp > 1:
            if command_group is None or command_group.size() != config.parallelism.dp:
                raise ValueError(
                    "Loom replicas require one command group spanning all GPUs"
                )
            self.replica_group = command_group
        self.command_group = command_group
        self.checkpoint_group = checkpoint_group
        self.sampler_group = sampler_group
        self.base_model = base_model
        self.hf_checkpoint = hf_checkpoint
        self.revision = revision
        self.preset = preset
        self.checkpoint_dir = Path(checkpoint_dir).absolute()
        budget = config.microbatch_tokens
        if budget is None or not config.head_chunk_size:
            raise ValueError("Loom needs a token budget and a chunked output head")
        self.max_context_length = max_context_length or budget
        if self.max_context_length > budget:
            raise ValueError("context length exceeds Loom microbatch_tokens")
        if getattr(model, "max_lora_rank", None) is not None:
            raise ValueError("Loom FFT requires a full-parameter model without LoRA")

        self.vocab_size = model.vocab_size
        self.model_id: str | None = None
        self.pending = False
        self.optimizer_step = 0
        self.failed = False
        self._reset_before_accept = False
        self._publish_version = 0
        self._published_step = -1
        self._sync: Any = None
        self._sync_target: StitchFFTControlTarget | None = None
        self._sync_model_id: str | None = None
        self._resolve_control = resolve_control or resolve_fft_control_from_env
        self._sync_factory = sync_factory
        self._bulletin_root = bulletin_root
        self._bulletin_volume = bulletin_volume
        self._checkpoint_volume = _volume("SPINDLE_CHECKPOINT_VOLUME")
        self._base_weights_digest = base_weights_digest(hf_checkpoint)
        self._checkpoint_captures: dict[str, dict[str, Any]] = {}
        self._sampler_captures: dict[str, SamplerPublication] = {}

        model.base_model_name_or_path = base_model
        model.base_model_revision = revision
        with ExitStack() as stack:
            self.trainer = stack.enter_context(
                loom.Trainer(model, config, loss_reduction=loom.LossReduction.SUM)
            )
            stack.callback(self._close_sync)
            self.resources = stack.pop_all()

    def _check_ready(self) -> None:
        if self.failed:
            raise BackendFailed("Loom FFT trainer failed, restore from a checkpoint")

    def _require_model(self, model_id: str) -> None:
        if self.model_id != model_id:
            raise KeyError(f"unknown model: {model_id}")

    @contextmanager
    def _mutation(self, operation: str) -> Generator[None]:
        try:
            yield
        except Exception as exc:
            self.failed = True
            raise BackendFailed(f"Loom FFT {operation} failed: {exc}") from exc

    def _close_sync(self) -> None:
        if self._sync is not None:
            with suppress(Exception):
                self._sync.close()
            self._sync = None
            self._sync_target = None
            self._sync_model_id = None

    def accept_model(self, model_id: str, spec: ModelSpec) -> None:
        self._check_ready()
        if spec.parameterization != "full" or spec.lora_config is not None:
            raise ValueError("Loom FFT backend requires full parameterization")
        if spec.base_model != self.base_model:
            raise ValueError(
                f"base model {spec.base_model!r} does not match deployment "
                f"{self.base_model!r}"
            )
        if self.model_id == model_id:
            return
        if self.model_id is not None:
            raise EngineSaturated(
                f"Loom FFT worker already hosts model {self.model_id}"
            )
        if self._reset_before_accept:
            raise BackendFailed(
                "Loom FFT worker requires a fresh container after unloading a model"
            )
        self.model_id = model_id
        self.pending = False
        self.optimizer_step = 0
        self._publish_version = 0
        self._published_step = -1
        self._close_sync()
        self._checkpoint_captures.clear()
        self._sampler_captures.clear()

    def forward_backward(
        self, batch: ForwardBatch
    ) -> tuple[ForwardBackwardOutput, ...]:
        self._check_ready()
        for item in batch.items:
            self._require_model(item.model_id)
        prepared, config = loom_batch.prepare(
            batch,
            None,
            self.vocab_size,
            self.max_context_length,
        )
        with self._mutation("batch"):
            outputs = loom_batch.execute(
                self.trainer,
                batch,
                prepared,
                config,
                self.replica_group,
                use_adapters=False,
            )
        if not batch.forward_only:
            self.pending = True
        return outputs

    def optim_step(
        self, model_ids: tuple[str, ...], adam: AdamParams
    ) -> tuple[OptimStepResponse, ...]:
        self._check_ready()
        if len(model_ids) != 1:
            raise ValueError("Loom FFT optim_step expects exactly one model ID")
        model_id = model_ids[0]
        self._require_model(model_id)
        if not self.pending:
            raise ValueError(f"no accumulated gradients for model {model_id}")
        try:
            metrics = self.trainer.optim_step(
                slot=None,
                lr=adam.learning_rate,
                betas=(adam.beta1, adam.beta2),
                eps=adam.eps,
                weight_decay=adam.weight_decay,
                max_grad_norm=adam.grad_clip_norm,
            )
        except ValueError:
            raise
        except FloatingPointError:
            self.pending = False
            return (
                OptimStepResponse(
                    metrics={
                        "update_successful:mean": 0.0,
                        "skipped_nonfinite:sum": 1.0,
                    }
                ),
            )
        except Exception as exc:
            self.failed = True
            raise BackendFailed(f"Loom FFT optimizer failed: {exc}") from exc
        self.pending = False
        updated = bool(metrics.updated_slots)
        self.optimizer_step += int(updated)
        return (
            OptimStepResponse(
                metrics={
                    "grad_norm:mean": metrics.grad_norm,
                    "update_successful:mean": float(updated),
                }
            ),
        )

    def _dcp_state(self) -> TrainingState:
        return TrainingState(
            self.trainer.model, self.trainer.optimizer, step=self.optimizer_step
        )

    def capture_checkpoint(
        self,
        model_id: str,
        snapshot_id: str,
        *,
        destination: str,
        include_optimizer: bool,
    ) -> None:
        self._check_ready()
        self._require_model(model_id)
        if snapshot_id in self._checkpoint_captures:
            raise ValueError(f"checkpoint snapshot already exists: {snapshot_id}")
        target = (
            self.checkpoint_dir
            / path_component(destination, "checkpoint name")
            / path_component(model_id, "model ID")
        )
        staging = target.parent / f"{STAGING_PREFIX}{target.name}.{snapshot_id}"
        dcp_dir = staging / _DCP_DIRNAME
        if _is_rank0(self.command_group):
            dcp_dir.mkdir(parents=True, exist_ok=True)
        _barrier(self.command_group)

        state = self._dcp_state()
        payload: dict[str, Any] = (
            {"train": state}
            if include_optimizer
            else {"train": state.model_state_dict()}
        )
        try:
            dcp.save(
                payload,
                checkpoint_id=dcp_dir,
                **_dcp_kwargs(self.command_group),
            )
        except BaseException:
            if _is_rank0(self.command_group):
                shutil.rmtree(staging, ignore_errors=True)
            raise

        metadata: dict[str, Any] = {
            "schema_version": 1,
            "checkpoint_format": LOOM_FFT_CHECKPOINT_FORMAT,
            "backend": "loom",
            "loom_revision": os.environ.get("SPINDLE_SOURCE_LOOM") or None,
            "base_model": self.base_model,
            "weights_revision": self.revision,
            "preset": self.preset,
            "engine_definition_id": os.environ.get("SPINDLE_DEFINITION_ID") or None,
            "parameterization": {"type": "full"},
            "lora_config": None,
            "optimizer_step": self.optimizer_step,
            "has_optimizer": include_optimizer,
        }
        if self._base_weights_digest is not None:
            metadata["base_weights_digest"] = self._base_weights_digest

        if _is_rank0(self.command_group):
            (staging / "metadata.json").write_text(
                json.dumps(metadata, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
        _barrier(self.command_group)
        self._checkpoint_captures[snapshot_id] = {
            "destination": destination,
            "staging": staging,
            "target": target,
        }

    def persist_checkpoint(
        self, snapshot_id: str, destination: str, *, overwrite: bool = False
    ) -> str:
        capture = self._checkpoint_captures.pop(snapshot_id)
        if capture["destination"] != destination:
            raise ValueError("snapshot destination does not match its capture")
        staging: Path = capture["staging"]
        target: Path = capture["target"]
        group = self.checkpoint_group
        if not _is_rank0(group):
            _barrier(group)
            return str(target)

        backup = target.with_name(f"{RETIRING_PREFIX}{target.name}")
        try:
            if self._checkpoint_volume is not None:
                self._checkpoint_volume.reload()
            if backup.exists():
                if target.exists():
                    shutil.rmtree(backup)
                else:
                    backup.rename(target)
                if self._checkpoint_volume is not None:
                    self._checkpoint_volume.commit()
            if target.exists():
                if not overwrite:
                    raise FileExistsError(f"checkpoint already exists: {target}")
                target.rename(backup)
            try:
                staging.rename(target)
                if self._checkpoint_volume is not None:
                    self._checkpoint_volume.commit()
            except BaseException:
                if not staging.exists() and target.exists():
                    target.rename(staging)
                if backup.exists() and not target.exists():
                    backup.rename(target)
                raise
            if backup.exists():
                with suppress(OSError, modal.exception.Error):
                    shutil.rmtree(backup)
                    if self._checkpoint_volume is not None:
                        self._checkpoint_volume.commit()
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            _barrier(group)
        return str(target)

    def load_checkpoint(
        self, model_id: str, uri: str, *, restore_optimizer: bool = False
    ) -> None:
        self._check_ready()
        self._require_model(model_id)
        path = Path(uri)
        if _is_rank0(self.command_group) and self._checkpoint_volume is not None:
            self._checkpoint_volume.reload()
        _barrier(self.command_group)

        meta_file = path / "metadata.json"
        if not meta_file.is_file():
            raise ValueError(f"Loom FFT checkpoint is missing metadata.json: {uri}")
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1:
            raise ValueError("not a supported Loom FFT checkpoint schema")
        if metadata.get("checkpoint_format") != LOOM_FFT_CHECKPOINT_FORMAT:
            raise ValueError(
                f"unsupported Loom FFT checkpoint format: {metadata.get('checkpoint_format')!r}"
            )
        if metadata.get("base_model") != self.base_model:
            raise ValueError("checkpoint base model does not match the deployment")
        if restore_optimizer and not metadata.get("has_optimizer", False):
            raise ValueError("checkpoint does not include optimizer state")

        dcp_dir = path / _DCP_DIRNAME
        state = self._dcp_state()
        with self._mutation("checkpoint load"):
            if restore_optimizer:
                dcp.load(
                    {"train": state},
                    checkpoint_id=dcp_dir,
                    **_dcp_kwargs(self.command_group),
                )
                self.optimizer_step = int(state.step)
            else:
                target = {"train": state.model_state_dict()}
                dcp.load(
                    target,
                    checkpoint_id=dcp_dir,
                    **_dcp_kwargs(self.command_group),
                )
                state.load_state_dict(target["train"])
                self.trainer.optimizer.state.clear()
                self.optimizer_step = 0
            self.trainer.zero_grad()
        self.pending = False
        # Base weights changed out-of-band; drop delta baseline so the next sync re-baselines.
        self._close_sync()

    def _ensure_gpu_delta_sync(
        self, model_id: str, *, refresh: bool = False
    ) -> tuple[Any, StitchFFTControlTarget]:
        target = self._sync_target
        if refresh or target is None or self._sync_model_id != model_id:
            target = self._resolve_control(model_id)
            if target is None:
                raise RuntimeError(
                    f"Stitch FFT control coordinates missing for model {model_id!r}"
                )
        recreate = (
            self._sync is None
            or self._sync_model_id != model_id
            or self._sync_target is None
            or self._sync_target.control_url != target.control_url
        )
        if recreate:
            self._close_sync()
            bulletin_root = (
                self._bulletin_root
                if self._bulletin_root is not None
                else os.environ.get("SPINDLE_BULLETIN_ROOT", "/bulletin")
            )
            bulletin_volume = (
                self._bulletin_volume
                if self._bulletin_volume is not None
                else os.environ.get("SPINDLE_BULLETIN_VOLUME")
            )
            versions_dir = Path(fft_versions_root(model_id, bulletin_root))
            commit = (
                modal.Volume.from_name(bulletin_volume, version=2).commit
                if bulletin_volume
                else None
            )
            if self._sync_factory is not None:
                sync = self._sync_factory(
                    target.control_url,
                    self.hf_checkpoint,
                    versions_dir,
                    versions_volume=bulletin_volume,
                    commit=commit,
                    process_group=self.command_group,
                )
            else:
                sync = GpuDeltaSync(
                    target.control_url,
                    self.hf_checkpoint,
                    versions_dir,
                    versions_volume=bulletin_volume,
                    upload_mode="none" if commit is None else "auto",
                    commit=commit,
                    process_group=self.command_group,
                )
            sync.publisher.initialize()
            self._sync = sync
            self._sync_model_id = model_id
        sync = self._sync
        needs_attach = (
            recreate
            or refresh
            or self._sync_target is None
            or self._sync_target.start_id != target.start_id
        )
        if needs_attach:
            head = (
                target.start_version
                if self._publish_version == 0
                else self._publish_version
            )
            sync.attach(
                target.start_id,
                start_version=target.start_version,
                head_version=head,
            )
        self._sync_target = target
        return sync, target

    def capture_sampler_snapshot(
        self,
        model_id: str,
        capture_id: str,
        requested_version: int,
    ) -> SamplerPublication:
        del requested_version
        self._check_ready()
        self._require_model(model_id)
        if self.pending:
            raise ValueError("cannot publish with accumulated gradients")
        if capture_id in self._sampler_captures:
            raise ValueError(f"sampler capture already exists: {capture_id}")
        if (
            self._publish_version > 0
            and self.optimizer_step == self._published_step
            and self._sync is not None
        ):
            receipt = SamplerPublication(
                publish_version=self._publish_version,
                base_model=self.base_model,
                optimizer_step=self.optimizer_step,
            )
            self._sampler_captures[capture_id] = receipt
            return receipt

        publish_version = self._publish_version + 1
        sync, target = self._ensure_gpu_delta_sync(model_id, refresh=False)
        for attempt in range(2):
            try:
                with sync.publish(publish_version) as pub:
                    for bucket in iter_local_weights(
                        self.trainer.model,
                        plan=sync.plan,
                        process_group=self.command_group,
                    ):
                        pub.submit_bucket(bucket)
                break
            except ModeConflictError:
                if attempt == 0:
                    prev_target = target
                    sync, target = self._ensure_gpu_delta_sync(model_id, refresh=True)
                    if target != prev_target:
                        continue
                raise

        self._publish_version = publish_version
        self._published_step = self.optimizer_step
        receipt = SamplerPublication(
            publish_version=publish_version,
            base_model=self.base_model,
            optimizer_step=self.optimizer_step,
        )
        self._sampler_captures[capture_id] = receipt
        return receipt

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        self._sampler_captures.pop(capture_id, None)

    def unload_model(self, model_id: str) -> None:
        if self.model_id != model_id:
            return
        self._close_sync()
        self.trainer.zero_grad()
        self.model_id = None
        self.pending = False
        self.optimizer_step = 0
        self._publish_version = 0
        self._published_step = -1
        self._reset_before_accept = True
        self._checkpoint_captures.clear()
        self._sampler_captures.clear()

    def close(self) -> None:
        self.resources.close()


def _build_full_model(
    spec: LoomBackendConfig,
    layout: loom.Parallelism,
    device: torch.device,
) -> Model:
    directory = Path(spec.hf_checkpoint)
    if spec.preset == QWEN_TEXT:
        model = build_qwen_text(directory, device, spec.max_context_length)
        return model.requires_grad_(True).train()
    preset = build_model(
        spec.preset,
        device=device,
        weights="pretrained",
        directory=directory,
        parallelism=layout,
    )
    if not isinstance(preset, Model):
        raise TypeError("Loom presets must return a Model")
    return preset


def build_executor() -> DistributedExecutor:
    settings = json.loads(os.environ["SPINDLE_BACKEND_CONFIG"])
    spec = LoomBackendConfig.model_validate(settings["loom"])
    if spec.parameterization != "full":
        raise ValueError("loom_fft executor requires parameterization='full'")
    command, checkpoint_group, sampler_group = initialize_distributed_runtime(
        distributed_persistence=True
    )
    with ExitStack() as resources:
        resources.callback(dist.destroy_process_group)
        world_size = dist.get_world_size()
        layout = loom.Parallelism(
            num_gpus=spec.dp * spec.cp, cp=spec.cp, ep=spec.ep, fsdp=spec.fsdp
        )
        layout.validate_runtime(world_size)
        device = torch.device("cuda", torch.cuda.current_device())
        config = loom.TrainingConfig(
            parallelism=layout,
            microbatch_tokens=spec.microbatch_tokens,
            head_chunk_size=spec.head_chunk_size,
            activation_checkpointing=ActivationCheckpointing(
                spec.activation_checkpointing
            ),
        )
        model = _build_full_model(spec, layout, device)
        backend = LoomFFTBackend(
            model,
            config,
            base_model=os.environ["SPINDLE_BASE_MODEL"],
            checkpoint_dir=Path(settings["checkpoint_dir"]),
            hf_checkpoint=spec.hf_checkpoint,
            revision=spec.weights_revision,
            command_group=command,
            checkpoint_group=checkpoint_group,
            sampler_group=sampler_group,
            max_context_length=spec.max_context_length,
            preset=spec.preset,
        )
        resources.enter_context(backend.resources)
        backend.resources = resources.pop_all()
    return DistributedExecutor(
        backend,
        command_group=command,
        checkpoint_persistence_group=checkpoint_group,
        sampler_persistence_group=sampler_group,
    )
