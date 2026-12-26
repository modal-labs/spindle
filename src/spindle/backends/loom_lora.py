"""One Loom trainer per rank with a reusable adapter slot per Tinker model."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import loom
import torch
import torch.distributed as dist
from loom.adapters import set_adapter_layout
from loom.layers.linear import attach_configured_lora
from loom.models import Model, build_model
from loom.models.deepseek_v41.checkpoint import PRESETS as DEEPSEEK_PRESETS
from loom.train import ActivationCheckpointing
from tinker import AdamParams, ForwardBackwardOutput, LoraConfig, OptimStepResponse

try:
    from loom.models.deepseek_v41.loader import build_deepseek as _build_deepseek
except ImportError:
    _build_deepseek = None

try:
    from loom.cli import expert_formats as _expert_formats
except ImportError:
    _expert_formats = None

from spindle.engine.spmd import DistributedExecutor, initialize_distributed_runtime
from spindle.errors import BackendFailed, EngineSaturated

from . import loom_batch
from .contract import Backend, ForwardBatch, ModelSpec, SamplerPublication
from .loom_config import (
    DEEPSEEK,
    DEEPSEEK_ATTENTION,
    INKLING,
    QWEN_TEXT,
    LoomBackendConfig,
    check_lora_request,
)
from .loom_publication import LoomSnapshots, has_loom_local_lora_export
from .loom_qwen_text import build_qwen_text


@dataclass
class Adapter:
    slot: int
    config: LoraConfig
    step: int = 0
    pending: bool = False


class LoomBackend(Backend):
    def __init__(
        self,
        model: Model,
        config: loom.TrainingConfig,
        *,
        base_model: str,
        checkpoint_dir: Path,
        revision: str | None = None,
        command_group: dist.ProcessGroup | None = None,
        sampler_group: dist.ProcessGroup | None = None,
        max_context_length: int | None = None,
        preset: str | None = None,
        hf_checkpoint: str | None = None,
        uses_shared_outer_expert_loras: bool | None = None,
        sampler_persistence_concurrency: int = 1,
    ) -> None:
        self.replica_group = None
        if config.parallelism.dp > 1:
            if command_group is None or command_group.size() != config.parallelism.dp:
                raise ValueError(
                    "Loom replicas require one command group spanning all GPUs"
                )
            self.replica_group = command_group
        self.base_model = base_model
        self.preset = preset
        budget = config.microbatch_tokens
        if budget is None or not config.head_chunk_size:
            raise ValueError("Loom needs a token budget and a chunked output head")
        self.max_context_length = max_context_length or budget
        if self.max_context_length > budget:
            raise ValueError("context length exceeds Loom microbatch_tokens")
        if model.max_lora_rank is None:
            raise ValueError("Loom requires dynamically allocated LoRA slots")
        self.vocab_size = model.vocab_size
        self.capacity = model.num_adapters
        self.max_rank = model.max_lora_rank
        self.adapters: dict[str, Adapter] = {}
        self.failed = False
        model.base_model_name_or_path = base_model
        model.base_model_revision = revision
        with ExitStack() as stack:
            self.trainer = stack.enter_context(
                loom.Trainer(model, config, loss_reduction=loom.LossReduction.SUM)
            )
            self.snapshots = LoomSnapshots(
                self.trainer,
                checkpoint_dir=checkpoint_dir,
                base_model=base_model,
                revision=revision,
                command_group=command_group,
                sampler_group=sampler_group,
                preset=preset,
                hf_checkpoint=hf_checkpoint,
                uses_shared_outer_expert_loras=uses_shared_outer_expert_loras,
                sampler_persistence_concurrency=sampler_persistence_concurrency,
            )
            stack.callback(self.snapshots.close)
            self.resources = stack.pop_all()

    def _check_ready(self) -> None:
        if self.failed:
            raise BackendFailed("Loom trainer failed, restore from a checkpoint")

    @contextmanager
    def _mutation(self, operation: str) -> Generator[None]:
        # A partial update can leave different ranks with different active slots or gradients.
        try:
            yield
        except Exception as exc:
            self.failed = True
            raise BackendFailed(f"Loom {operation} failed: {exc}") from exc

    def accept_model(self, model_id: str, spec: ModelSpec) -> None:
        self._check_ready()
        lora = spec.lora_config
        if spec.base_model != self.base_model or lora is None:
            raise ValueError(f"expected a LoRA for {self.base_model}")
        if model_id in self.adapters:
            if self.adapters[model_id].config != lora:
                raise ValueError(f"model {model_id} already has a different LoRA")
            return
        check_lora_request(lora, self.max_rank, self.preset)
        free = set(range(self.capacity)) - {a.slot for a in self.adapters.values()}
        if not free:
            raise EngineSaturated("no free Loom adapter slots")
        slot = min(free)
        adapter = loom.LoRAConfig(
            rank=lora.rank,
            train_attn=lora.train_attn,
            train_mlp=lora.train_mlp,
            train_unembed=lora.train_unembed,
        )
        with self._mutation("adapter initialization"):
            self.trainer.add_adapter(adapter, slot=slot, seed=lora.seed or 0)
        self.adapters[model_id] = Adapter(slot, lora)

    def forward_backward(
        self, batch: ForwardBatch
    ) -> tuple[ForwardBackwardOutput, ...]:
        self._check_ready()
        prepared, config = loom_batch.prepare(
            batch,
            {k: a.slot for k, a in self.adapters.items()},
            self.vocab_size,
            self.max_context_length,
        )
        with self._mutation("batch"):
            outputs = loom_batch.execute(
                self.trainer, batch, prepared, config, self.replica_group
            )
        if not batch.forward_only:
            for item in batch.items:
                self.adapters[item.model_id].pending = True
        return outputs

    def optim_step(
        self, model_ids: tuple[str, ...], adam: AdamParams
    ) -> tuple[OptimStepResponse, ...]:
        self._check_ready()
        if not model_ids or len(set(model_ids)) != len(model_ids):
            raise ValueError("expected distinct model IDs")
        for model_id in model_ids:
            if model_id not in self.adapters or not self.adapters[model_id].pending:
                raise ValueError(f"no accumulated gradients for model {model_id}")
        results = []
        for model_id in model_ids:
            adapter = self.adapters[model_id]
            try:
                metrics = self.trainer.optim_step(
                    slot=adapter.slot,
                    lr=adam.learning_rate,
                    betas=(adam.beta1, adam.beta2),
                    eps=adam.eps,
                    weight_decay=adam.weight_decay,
                    max_grad_norm=adam.grad_clip_norm,
                )
            except ValueError:
                raise
            except FloatingPointError:
                adapter.pending = False
                results.append(
                    OptimStepResponse(
                        metrics={
                            "update_successful:mean": 0.0,
                            "skipped_nonfinite:sum": 1.0,
                        }
                    )
                )
                continue
            except Exception as exc:
                self.failed = True
                raise BackendFailed(f"Loom optimizer failed: {exc}") from exc
            adapter.pending = False
            updated = adapter.slot in metrics.updated_slots
            adapter.step += int(updated)
            results.append(
                OptimStepResponse(
                    metrics={
                        "grad_norm:mean": metrics.grad_norm,
                        "update_successful:mean": float(updated),
                    }
                )
            )
        return tuple(results)

    def capture_checkpoint(
        self,
        model_id: str,
        snapshot_id: str,
        *,
        destination: str,
        include_optimizer: bool,
    ) -> None:
        self._check_ready()
        self.snapshots.capture_checkpoint(
            model_id,
            snapshot_id,
            self.adapters[model_id],
            destination=destination,
            include_optimizer=include_optimizer,
        )

    def persist_checkpoint(
        self, snapshot_id: str, destination: str, *, overwrite: bool = False
    ) -> str:
        return self.snapshots.persist_checkpoint(
            snapshot_id, destination, overwrite=overwrite
        )

    def load_checkpoint(
        self, model_id: str, uri: str, *, restore_optimizer: bool = False
    ) -> None:
        self._check_ready()
        adapter = self.adapters[model_id]
        adapter.step = self.snapshots.load_checkpoint(
            uri, adapter, restore_optimizer=restore_optimizer
        )
        adapter.pending = False

    def capture_sampler_snapshot(
        self,
        model_id: str,
        capture_id: str,
        requested_version: int,
    ) -> SamplerPublication:
        self._check_ready()
        return self.snapshots.capture_sampler_snapshot(
            model_id, capture_id, requested_version, self.adapters[model_id]
        )

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        self.snapshots.publish_sampler_snapshot(capture_id)

    def unload_model(self, model_id: str) -> None:
        self._check_ready()
        if model_id in self.adapters:
            with self._mutation("adapter removal"):
                self.trainer.remove_adapter(slot=self.adapters[model_id].slot)
            del self.adapters[model_id]

    def close(self) -> None:
        self.resources.close()


def _build_model(
    spec: LoomBackendConfig,
    layout: loom.Parallelism,
    device: torch.device,
    *,
    expert_weights: object = None,
) -> Model:
    assert spec.max_lora_rank is not None
    maximum = loom.LoRAConfig(
        rank=spec.max_lora_rank,
        train_mlp=spec.preset != INKLING,
        train_unembed=spec.preset != DEEPSEEK,
        attn_targets=DEEPSEEK_ATTENTION if spec.preset == DEEPSEEK else None,
    )
    directory = Path(spec.hf_checkpoint)
    model: Model
    if spec.preset == QWEN_TEXT:
        model = build_qwen_text(directory, device, spec.max_context_length)
    elif spec.preset == DEEPSEEK:
        # The sampler supports shared experts only, so skip Loom's routed expert banks.
        if _build_deepseek is not None:
            model = _build_deepseek(
                DEEPSEEK_PRESETS[spec.preset],
                device,
                torch.bfloat16,
                "pretrained",
                layout,
                directory=directory,
            )
        else:
            from loom.models.base import BuildOptions

            model = DEEPSEEK_PRESETS[spec.preset].build(
                BuildOptions(
                    device=device,
                    dtype=torch.bfloat16,
                    weights="pretrained",
                    parallelism=layout,
                    directory=directory,
                )
            )
    else:
        build_kwargs: dict[str, Any] = {
            "device": device,
            "weights": "pretrained",
            "directory": directory,
            "max_lora_config": maximum,
            "num_adapters": spec.num_adapters,
            "parallelism": layout,
        }
        if "expert_weights" in inspect.signature(build_model).parameters:
            build_kwargs["expert_weights"] = expert_weights
        preset = build_model(spec.preset, **build_kwargs)
        if not isinstance(preset, Model):
            raise TypeError("Loom presets must return a Model")
        return preset

    attach_configured_lora(model, (maximum,) * spec.num_adapters)
    model.max_lora_config = maximum
    model.max_lora_rank = maximum.rank
    set_adapter_layout(model, (None,) * spec.num_adapters)
    return model.train()


def build_executor() -> DistributedExecutor:
    settings = json.loads(os.environ["SPINDLE_BACKEND_CONFIG"])
    spec = LoomBackendConfig.model_validate(settings["loom"])
    distributed_sampler = has_loom_local_lora_export()
    command, _, sampler_group = initialize_distributed_runtime(
        distributed_persistence=distributed_sampler
    )
    sampler_concurrency = int(
        os.environ.get("SPINDLE_SAMPLER_PERSISTENCE_CONCURRENCY", "1")
    )
    with ExitStack() as resources:
        resources.callback(dist.destroy_process_group)
        world_size = dist.get_world_size()
        layout = loom.Parallelism(
            num_gpus=spec.dp * spec.cp, cp=spec.cp, ep=spec.ep, fsdp=spec.fsdp
        )
        layout.validate_runtime(world_size)
        device = torch.device("cuda", torch.cuda.current_device())
        config_kwargs: dict[str, Any] = {
            "parallelism": layout,
            "microbatch_tokens": spec.microbatch_tokens,
            "head_chunk_size": spec.head_chunk_size,
            "activation_checkpointing": ActivationCheckpointing(
                spec.activation_checkpointing
            ),
        }
        expert_weights = None
        if _expert_formats is not None:
            expert_weights, expert_compute = _expert_formats(
                spec.preset, device, pretrained=True, lora_rank=spec.max_lora_rank
            )
            if "expert_compute" in inspect.signature(loom.TrainingConfig).parameters:
                config_kwargs["expert_compute"] = expert_compute
        config = loom.TrainingConfig(**config_kwargs)
        model = _build_model(spec, layout, device, expert_weights=expert_weights)
        backend = LoomBackend(
            model,
            config,
            base_model=os.environ["SPINDLE_BASE_MODEL"],
            checkpoint_dir=Path(settings["checkpoint_dir"]),
            revision=spec.weights_revision,
            command_group=command,
            sampler_group=sampler_group if distributed_sampler else None,
            max_context_length=spec.max_context_length,
            preset=spec.preset,
            hf_checkpoint=spec.hf_checkpoint,
            uses_shared_outer_expert_loras=spec.uses_shared_outer_expert_loras,
            sampler_persistence_concurrency=sampler_concurrency,
        )
        resources.enter_context(backend.resources)
        backend.resources = resources.pop_all()
    return DistributedExecutor(
        backend,
        command_group=command,
        sampler_persistence_group=sampler_group if distributed_sampler else None,
    )
