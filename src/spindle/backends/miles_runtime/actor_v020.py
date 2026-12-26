"""Spindle actor using Miles v0.2.0's native adapter state."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any

import modal
from miles.backends.megatron_utils import model as megatron_model
from miles.backends.megatron_utils.lora import model as lora_model
from miles.backends.megatron_utils.lora.actor import MultiLoRATrainRayActor
from miles.backends.megatron_utils.lora.checkpoint import LayerWiseSlotMembers
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import (
    save_adapter_dir,
    write_sampler_export,
)
from miles.backends.training_utils.checkpoint.adapter.adapter_state import (
    agree_on_failure_context,
    is_rank0,
)
from miles.backends.training_utils.loss.hub import (
    logit_processors,
    math_utils,
    tinker_losses,
)
from miles.backends.training_utils.replay.data import fill_replay_data
from miles.ray.rollout import train_data_conversion
from miles.ray.specs import train as train_specs
from miles.utils import distributed_utils
from miles.utils.replay_base import routing_replay_manager
from miles.utils.workers.rpc.common.metadata import rpc

from spindle.backends.score_centering import REPLAY_LOSSES
from spindle.backends.stitch_adapters import (
    CoalescedCommitter,
    StitchAdapterPublisher,
    adapters_root_from_env,
    lora_sync_mode_from_env,
    resolve_stitch_control_from_env,
)

from .actor_shared import (
    ProfiledActor,
    install_replay_patches,
    mark_actor_initialized,
    pin_fla_kernels_if_loaded,
    use_distributed_timeout_for_gloo,
)
from .native_checkpoint import validate_adapter
from .qwen3_vl_cp import install_qwen3_vl_cp_position_ids
from .volumes import sync_checkpoint_volume

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

_SAMPLER_CAPTURE_ROOT = Path("/tmp/spindle-sampler-captures")
_DECLARED_CONCURRENCY_GROUPS = getattr(train_specs, "TRAINER_CONCURRENCY_GROUPS", {})


def _concurrency_group(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    # Older frozen v0.2.0 images omit these groups; annotating them breaks FT startup.
    if name in _DECLARED_CONCURRENCY_GROUPS:
        return rpc(concurrency_group=name)
    return lambda fn: fn


def _valid_capture_id(capture_id: str) -> bool:
    return (
        bool(capture_id)
        and capture_id not in {".", ".."}
        and "/" not in capture_id
        and Path(capture_id).name == capture_id
    )


class WeightsOnlyMembers(LayerWiseSlotMembers):
    def export_adapter_state(self, slot: int) -> object:
        state = super().export_adapter_state(slot)
        return replace(state, exp_avgs=[], exp_avg_sqs=[], has_optimizer_state=False)


class SpindleMilesTrainRayActor(ProfiledActor, MultiLoRATrainRayActor):
    def init(self, args: TrainerConfig, role: str, **kwargs: object) -> int | None:
        use_distributed_timeout_for_gloo(args.backend.distributed_timeout_minutes)
        if args.megatron_to_hf_mode == "bridge":
            # Native workers do not use the Bridge Qwen-VL provider.
            from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import (
                model as qwen3_vl_model,
            )
            from miles_plugins.models import qwen3_vl as miles_qwen3_vl

            install_qwen3_vl_cp_position_ids(
                bridge_model=qwen3_vl_model, miles_qwen3_vl=miles_qwen3_vl
            )
        result = MultiLoRATrainRayActor.init(self, args, role, **kwargs)
        pin_fla_kernels_if_loaded()
        mark_actor_initialized()
        return result

    def load_slot(
        self,
        slot: int,
        rank: int,
        alpha: float,
        source: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, object] | None:
        if source is not None:
            sync_checkpoint_volume("reload", group=distributed_utils.get_gloo_group())
            # Miles checks keys and shapes, not that each shard on the volume is complete.
            with agree_on_failure_context():
                validate_adapter(Path(source["path"]), checkpoint=True)
        return MultiLoRATrainRayActor.load_slot(
            self,
            slot,
            rank,
            alpha,
            source=source,
            **({"seed": seed} if seed is not None and source is None else {}),
        )

    def commit_checkpoint_volume(self) -> None:
        sync_checkpoint_volume("commit", group=distributed_utils.get_gloo_group())

    @_concurrency_group("checkpoint_io")
    def persist_slot_checkpoint(
        self,
        snapshot_id: str,
        directory: str,
        cross_node: bool = False,
    ) -> str:
        written = super().persist_slot_checkpoint(snapshot_id, directory)
        if cross_node:
            sync_checkpoint_volume("commit", group=self._checkpoint_gloo_group)
        return written

    def capture_sampler_snapshot(
        self,
        slot: int,
        capture_id: str,
        parametrization_fields: dict[str, Any],
    ) -> dict[str, object] | None:
        """Export the slot's bf16 PEFT adapter to rank-0 local tmpfs."""
        self._heartbeat.bump()
        if not _valid_capture_id(capture_id):
            return {
                "error": f"invalid sampler capture id: {capture_id!r}",
                "error_category": "user",
            }
        parametrization = self.adapter_slots.parametrization(**parametrization_fields)
        slot_rank = self.adapter_slots.lora_rank(slot)
        if parametrization.lora_rank != slot_rank:
            return {
                "error": (
                    f"sampler export rank {parametrization.lora_rank} does not match "
                    f"slot {slot} rank {slot_rank}"
                ),
                "error_category": "user",
            }
        directory = _SAMPLER_CAPTURE_ROOT / capture_id
        with agree_on_failure_context():
            if is_rank0():
                directory.mkdir(parents=True, exist_ok=True)
        try:
            write_sampler_export(
                directory,
                self.adapter_slots,
                slot,
                parametrization,
                self.adapter_slots.targets,
                lora_dropout=self.args.lora_dropout,
            )
        except BaseException:
            if is_rank0():
                shutil.rmtree(directory, ignore_errors=True)
            raise
        return None

    @_concurrency_group("sampler_io")
    def publish_sampler_snapshot(
        self,
        capture_id: str,
        model_id: str,
        publish_version: int,
        bulletin_root: str,
        bulletin_volume: str | None = None,
    ) -> None:
        """Publish rank-0 tmpfs sampler export via Stitch MultiLoraSync and remove tmpfs."""
        if not _valid_capture_id(capture_id):
            raise ValueError(f"invalid sampler capture id: {capture_id!r}")
        directory = _SAMPLER_CAPTURE_ROOT / capture_id
        try:
            validate_adapter(directory, checkpoint=False)
            publisher = getattr(self, "_stitch_publisher", None)
            if publisher is None:
                mode = lora_sync_mode_from_env()
                adapters_root = adapters_root_from_env(bulletin_root)
                committer = (
                    CoalescedCommitter(
                        lambda: modal.Volume.from_name(
                            bulletin_volume, version=2
                        ).commit()
                    )
                    if bulletin_volume is not None
                    else None
                )
                publisher = StitchAdapterPublisher(
                    adapters_root,
                    mode=mode,
                    commit=committer.commit if committer is not None else None,
                    resolve_control=lambda: resolve_stitch_control_from_env(mode),
                    codec="auto",
                )
                self._stitch_publisher = publisher
            publisher.publish_dir(
                model_id,
                int(publish_version),
                directory,
                capture_id=capture_id,
            )
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def save_slot_weights(
        self, slot: int, root: str, name: str, parametrization_fields: dict[str, object]
    ) -> object:
        return save_adapter_dir(
            Path(root),
            name,
            WeightsOnlyMembers(self.adapter_slots, self.slot_optimizers),
            slot,
            self.adapter_slots.parametrization(**parametrization_fields),
            tenant_digest="spindle",
        )


def _with_vocabulary(function: Callable[..., object]) -> Callable[..., object]:
    @wraps(function)
    def call(args: TrainerConfig, *positional: object, **keywords: object) -> object:
        values = dict(args)
        values["vocab_size"] = args.backend.vocab_size
        return function(Namespace(**values), *positional, **keywords)

    return call


install_replay_patches(
    megatron_model=megatron_model,
    lora_model=lora_model,
    logit_processors=logit_processors,
    tinker_losses=tinker_losses,
    math_utils=math_utils,
    fill_replay_data=fill_replay_data,
    routing_replay_manager=routing_replay_manager,
    train_data_conversion=train_data_conversion,
)
tinker_losses._target_logprobs = _with_vocabulary(tinker_losses._target_logprobs)
for _loss in REPLAY_LOSSES:
    tinker_losses.TINKER_LOSS_FUNCTIONS[_loss] = _with_vocabulary(
        tinker_losses.TINKER_LOSS_FUNCTIONS[_loss]
    )
