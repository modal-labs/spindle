"""One Loom trainer per rank with a reusable adapter slot per Tinker model."""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import loom
import torch
import torch.distributed as dist
from loom.adapters import set_adapter_layout
from loom.layers.linear import attach_configured_lora
from loom.models import Model, build_model
from loom.models.deepseek_v41.checkpoint import PRESETS as DEEPSEEK_PRESETS
from loom.models.deepseek_v41.loader import build_deepseek
from loom.train import ActivationCheckpointing
from tinker import AdamParams, ForwardBackwardOutput, LoraConfig, OptimStepResponse

from spindle.engine.spmd import DistributedExecutor, initialize_distributed_runtime
from spindle.errors import BackendFailed, EngineSaturated

from . import loom_batch
from .contract import Backend, ForwardBatch, ModelSpec, SamplerPublication
from .loom_config import (
    DEEPSEEK,
    DEEPSEEK_ATTENTION,
    DEEPSEEK_SHARED,
    QWEN_TEXT,
    LoomBackendConfig,
    check_lora_request,
)
from .loom_publication import LoomSnapshots
from .loom_qwen_text import build_qwen_text
from .loom_replay import bind_replay_forward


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
        max_context_length: int | None = None,
        preset: str | None = None,
        hf_checkpoint: str | None = None,
        topology: Mapping[str, int] | None = None,
        peft_target_modules: tuple[str, ...] = (),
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
                loom.Trainer[loom_batch.Pack](
                    model, config, forward_fn=loom_batch.score, loss_reduction="sum"
                )
            )
            bind_replay_forward(self.trainer.model)
            self.snapshots = LoomSnapshots(
                self.trainer,
                checkpoint_dir=checkpoint_dir,
                base_model=base_model,
                revision=revision,
                command_group=command_group,
                preset=preset,
                hf_checkpoint=hf_checkpoint,
                topology=topology,
                peft_target_modules=peft_target_modules,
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
            adapter.step += 1
            results.append(
                OptimStepResponse(
                    metrics={
                        "grad_norm:mean": metrics.grad_norm,
                        "update_successful:mean": 1.0,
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
        adapter = self.adapters[model_id]
        self.snapshots.capture_checkpoint(
            model_id,
            snapshot_id,
            slot=adapter.slot,
            lora_config=adapter.config,
            optimizer_step=adapter.step,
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
            uri,
            slot=adapter.slot,
            lora_config=adapter.config,
            restore_optimizer=restore_optimizer,
        )
        adapter.pending = False

    def capture_sampler_snapshot(
        self,
        model_id: str,
        capture_id: str,
        requested_version: int,
    ) -> SamplerPublication:
        self._check_ready()
        adapter = self.adapters[model_id]
        return self.snapshots.capture_sampler_snapshot(
            model_id,
            capture_id,
            requested_version,
            slot=adapter.slot,
            rank=adapter.config.rank,
            optimizer_step=adapter.step,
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
    spec: LoomBackendConfig, layout: loom.Parallelism, device: torch.device
) -> Model:
    if spec.preset == QWEN_TEXT:
        text_model = build_qwen_text(
            Path(spec.hf_checkpoint), device, spec.max_context_length
        )
        text_model.attach_adapters(
            (loom.LoRAConfig(spec.max_lora_rank),) * spec.num_adapters
        )
        text_model.max_lora_rank = spec.max_lora_rank
        set_adapter_layout(text_model, (None,) * spec.num_adapters)
        return text_model.train()
    if spec.preset == DEEPSEEK:
        # Loom's default attachment also trains routed experts and wo_a, which the sampler cannot load.
        model = build_deepseek(
            DEEPSEEK_PRESETS[spec.preset],
            device,
            torch.bfloat16,
            "pretrained",
            layout,
            directory=Path(spec.hf_checkpoint),
        )
        model.lora_attention_targets = DEEPSEEK_ATTENTION
        model.lora_mlp_targets = DEEPSEEK_SHARED
        adapter = loom.LoRAConfig(spec.max_lora_rank, train_unembed=False)
        attach_configured_lora(model, (adapter,) * spec.num_adapters)
        model.max_lora_rank = spec.max_lora_rank
        set_adapter_layout(model, (None,) * spec.num_adapters)
        return model.train()
    model = build_model(
        spec.preset,
        device=device,
        weights="pretrained",
        directory=spec.hf_checkpoint,
        max_lora_rank=spec.max_lora_rank,
        num_adapters=spec.num_adapters,
        parallelism=layout,
        expert_weights=spec.expert_weights,
    )
    if not isinstance(model, Model):
        raise TypeError("Loom presets must return a Model")
    return model


def build_executor() -> DistributedExecutor:
    settings = json.loads(os.environ["SPINDLE_BACKEND_CONFIG"])
    spec = LoomBackendConfig.model_validate(settings["loom"])
    command, checkpoints, samplers = initialize_distributed_runtime()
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
        config = loom.TrainingConfig(
            parallelism=layout,
            microbatch_tokens=spec.microbatch_tokens,
            head_chunk_size=spec.head_chunk_size,
            activation_checkpointing=ActivationCheckpointing(
                spec.activation_checkpointing
            ),
        )
        model = _build_model(
            spec, layout, torch.device("cuda", torch.cuda.current_device())
        )
        backend = LoomBackend(
            model,
            config,
            base_model=os.environ["SPINDLE_BASE_MODEL"],
            checkpoint_dir=Path(settings["checkpoint_dir"]),
            revision=spec.weights_revision,
            command_group=command,
            max_context_length=spec.max_context_length,
            preset=spec.preset,
            hf_checkpoint=spec.hf_checkpoint,
            topology={
                "world_size": world_size,
                "data_parallel_size": layout.dp,
                "tensor_model_parallel_size": 1,
                "context_parallel_size": spec.cp,
                "expert_model_parallel_size": spec.ep,
                "expert_tensor_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "fsdp_size": spec.fsdp,
            },
            peft_target_modules=spec.peft_target_modules,
            uses_shared_outer_expert_loras=spec.uses_shared_outer_expert_loras,
            sampler_persistence_concurrency=sampler_concurrency,
        )
        resources.enter_context(backend.resources)
        backend.resources = resources.pop_all()
    return DistributedExecutor(
        backend,
        command_group=command,
        checkpoint_persistence_group=checkpoints,
        sampler_persistence_group=samplers,
        rank0_sampler_persistence=True,
    )
