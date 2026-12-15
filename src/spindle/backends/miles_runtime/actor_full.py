"""Full-parameter Spindle actor on Miles' Megatron trainer."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

# Miles' actor module only imports cleanly once the LoRA package has loaded.
import miles.backends.megatron_utils.lora.native  # noqa: F401
from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.lora import model as lora_model
from miles.backends.megatron_utils.megatron_to_hf import converter_model_name
from miles.backends.megatron_utils.megatron_to_hf.inkling2 import (
    inkling2_quantization_config,
)
from miles.backends.megatron_utils.update_weight.hf_weight_iterator import (
    get_hf_weight_iterator,
)
from miles.backends.training_utils.data.rollout import get_rollout_data
from miles.backends.training_utils.parallel import get_parallel_state
from miles.backends.training_utils.weight_update.hf_weight_iterator import (
    WeightUpdatePlacement,
)
from safetensors.torch import save_file

from spindle.backends.megatron_runtime.fft.checkpoint import (
    capture_fft_optimizer_state,
    restore_fft_optimizer_state,
)
from spindle.backends.megatron_runtime.fft.delta import FFTDeltaWriter

# Installs the Miles patches shared with the LoRA actor.
from . import actor_v020  # noqa: F401
from .expert_layout import restack_experts
from .actor_shared import (
    ProfiledActor,
    mark_actor_initialized,
    pin_fla_kernels_if_loaded,
    use_distributed_timeout_for_gloo,
)

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

_SKIPPED_BASE_PREFIXES = ("mtp.", "model.visual.")
_HF_METADATA_SUFFIXES = (".json", ".jinja", ".txt", ".model", ".tiktoken")
_SHARD_BYTES = 4 << 30


class FullTinkerActor(MegatronTrainRayActor):
    """Tinker training calls on every parameter of Miles' Megatron model."""

    def _init_training_state(self) -> None:
        model_name = converter_model_name(self.args, self.hf_config)
        quantization_config = (
            inkling2_quantization_config(self.args.hf_checkpoint)
            if "inkling2" in model_name
            else getattr(self.hf_config, "quantization_config", None)
        )
        self.weight_updater = None
        self.snapshot_publisher = None
        self._hf_weights = get_hf_weight_iterator(
            self.args,
            self.model,
            required_placement=WeightUpdatePlacement(gather_pp=True),
            model_name=model_name,
            quantization_config=quantization_config,
        )
        text_config = getattr(self.hf_config, "text_config", None) or self.hf_config
        self._num_experts = getattr(text_config, "n_routed_experts", None) or getattr(
            text_config, "num_experts", 0
        )
        self._delta_writer: FFTDeltaWriter | None = None
        self._sampler_captures: dict[str, Any] = {}
        self._zero_grads()

    def forward_backward(self, batch_id: int, rollout_data_ref: object) -> dict:
        return self._run(batch_id, rollout_data_ref, forward_only=False)

    def forward_only(self, batch_id: int, rollout_data_ref: object) -> dict:
        return self._run(batch_id, rollout_data_ref, forward_only=True)

    def _run(
        self, batch_id: int, rollout_data_ref: object, *, forward_only: bool
    ) -> dict:
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store_read=self.output_store_read,
                train_parallel_config=get_parallel_state().train_parallel_config(
                    supports_precomputed_schedule=True
                ),
                token_space_processor=self.token_space_processor,
            )
            stack.enter_context(store_get_result)
            result = lora_model.run_forward_backward(
                self.args,
                batch_id,
                self.model,
                None,
                rollout_data,
                forward_only=forward_only,
            )
        self.prof.step(rollout_id=batch_id)
        return result

    def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        """Step every parameter with the client's Adam settings; slot 0 is the model."""
        self._heartbeat.bump()
        (adam,) = adam_params_by_slot.values()
        for group in self.optimizer.param_groups:
            group["lr"] = adam["learning_rate"] * group.get("lr_mult", 1.0)
            group["betas"] = (adam["beta1"], adam["beta2"])
            group["eps"] = adam["eps"]
            group["weight_decay"] = adam["weight_decay"] * group.get("wd_mult", 1.0)
        self.optimizer.config.clip_grad = adam["grad_clip_norm"]
        try:
            if self.optimizer.prepare_grads():
                return {0: {"skipped_nonfinite": 1.0}}
            grad_norm = float(self.optimizer.get_grad_norm())
            if not math.isfinite(grad_norm):
                return {0: {"skipped_nonfinite": 1.0}}
            successful, grad_norm, _ = self.optimizer.step()
            if not successful:
                return {0: {"skipped_nonfinite": 1.0}}
            return {0: {"grad_norm": float(grad_norm)}}
        finally:
            self._zero_grads()

    def _zero_grads(self) -> None:
        for chunk in self.model:
            chunk.zero_grad_buffer()
        self.optimizer.zero_grad()

    def capture_full_sampler_snapshot(
        self,
        capture_id: str,
        model_id: str,
        publish_version: int,
        optimizer_step: int,
        base_model: str,
        bulletin_root: str,
        definition_revision: str | None,
    ) -> dict[str, float] | None:
        """Encode the weights against the last publication; rank 0 keeps the delta."""
        self._heartbeat.bump()
        if self._delta_writer is None:
            self._delta_writer = FFTDeltaWriter(skip_prefixes=_SKIPPED_BASE_PREFIXES)
        snapshot = self._delta_writer.capture(
            weights=self._checkpoint_weights(),
            model_id=model_id,
            publish_version=publish_version,
            optimizer_step=optimizer_step,
            base_model=base_model,
            hf_checkpoint=self.args.hf_checkpoint,
            bulletin_root=bulletin_root,
            definition_revision=definition_revision,
        )
        if dist.get_rank() != 0:
            return None
        self._sampler_captures[capture_id] = snapshot
        return snapshot.metrics

    def publish_full_sampler_snapshot(
        self, capture_id: str, bulletin_root: str, bulletin_volume: str
    ) -> dict[str, str] | None:
        snapshot = self._sampler_captures.pop(capture_id, None)
        if dist.get_rank() != 0:
            return None
        if snapshot is None:
            raise KeyError(f"unknown sampler capture: {capture_id}")
        # Rank-0 file IO: a failed publish fails the request, not the trainer.
        try:
            self._delta_writer.persist(
                snapshot, bulletin_root=bulletin_root, bulletin_volume=bulletin_volume
            )
        except OSError as error:
            return {
                "error": f"sampler publish failed: {error}",
                "error_category": "user",
            }
        return None

    def reset_sampler_snapshots(self) -> None:
        self._delta_writer = None
        self._sampler_captures.clear()

    def save_full_checkpoint(self, path: str, include_optimizer: bool) -> None:
        """Rank 0 writes Hugging Face weights; every rank writes its optimizer shard."""
        self._heartbeat.bump()
        directory = Path(path)
        rank = dist.get_rank()
        if rank == 0:
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)
        dist.barrier()
        weight_map = {}
        shard: dict[str, torch.Tensor] = {}
        shard_bytes = 0

        def flush() -> None:
            nonlocal shard, shard_bytes
            if shard:
                filename = f"model-{len(set(weight_map.values())) + 1:05d}.safetensors"
                save_file(shard, directory / filename, metadata={"format": "pt"})
                weight_map.update(dict.fromkeys(shard, filename))
            shard, shard_bytes = {}, 0

        for name, tensor in self._checkpoint_weights():
            shard[name] = tensor.detach().to("cpu").contiguous()
            shard_bytes += shard[name].numel() * shard[name].element_size()
            if shard_bytes >= _SHARD_BYTES:
                flush()
        if rank == 0:
            flush()
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2)
            )
            for source in Path(self.args.hf_checkpoint).iterdir():
                if (
                    source.is_file()
                    and source.suffix in _HF_METADATA_SUFFIXES
                    and source.name != "model.safetensors.index.json"
                ):
                    shutil.copy2(source, directory / source.name)
        if include_optimizer:
            dist.barrier()
            state = {
                "model": [_to_cpu(chunk.state_dict()) for chunk in self.model],
                "optimizer": capture_fft_optimizer_state(
                    self.optimizer,
                    use_distributed_optimizer=self._distributed_optimizer,
                ),
            }
            torch.save(state, directory / f"training_state_rank{rank:05d}.pt")
        dist.barrier()

    def load_full_checkpoint(self, path: str) -> None:
        self._heartbeat.bump()
        state = torch.load(
            Path(path) / f"training_state_rank{dist.get_rank():05d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        for chunk, chunk_state in zip(self.model, state["model"], strict=True):
            chunk.load_state_dict(chunk_state, strict=True)
        self.optimizer.reload_model_params()
        restore_fft_optimizer_state(
            self.optimizer,
            state["optimizer"],
            use_distributed_optimizer=self._distributed_optimizer,
        )
        self._zero_grads()
        self.reset_sampler_snapshots()

    @property
    def _distributed_optimizer(self) -> bool:
        return bool(self.args.backend.use_distributed_optimizer)

    def _checkpoint_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        buckets = self._hf_weights.iter_hf_weights(dict(self._named_actor_weights()))
        if dist.get_rank() != 0:
            for _ in buckets:
                pass
            return
        yield from restack_experts(
            (item for bucket in buckets for item in bucket), self._num_experts
        )


class SpindleMilesFullTrainRayActor(ProfiledActor, FullTinkerActor):  # ty: ignore[incompatible-method-override]
    def init(self, args: TrainerConfig, role: str, **kwargs: object) -> int | None:
        use_distributed_timeout_for_gloo(args.backend.distributed_timeout_minutes)
        result = FullTinkerActor.init(self, args, role, **kwargs)
        pin_fla_kernels_if_loaded()
        mark_actor_initialized()
        return result


def _to_cpu(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu(item) for item in value)
    return value
