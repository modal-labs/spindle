"""Miles v0.2.0 configuration and adapter-directory API."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from miles.utils.args.runtime import AllConfig
    from miles.tinker.runtime import MilesBackend


from argparse import Namespace
from pathlib import Path
from typing import Any

from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    base_model_fingerprint,
)
from miles.ray.placement_group import create_trainer_handles
from miles.ray.specs.train import ACTOR_ROLE, TrainerSpec, compute_trainer_configs
from miles.ray.train.init_request import TrainerControllerInitRequest
from miles.ray.wiring import compute_backend_capability
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets


CHECKPOINT_FORMAT = "miles_adapter_state"
ACTOR_CLASSES = {
    "miles.backends.megatron_utils.lora.actor.MultiLoRATrainRayActor": (
        "spindle.backends.miles_runtime.actor_v020.SpindleMilesTrainRayActor"
    ),
    "miles.backends.megatron_utils.actor.MegatronTrainRayActor": (
        "spindle.backends.miles_runtime.actor_full.SpindleMilesFullTrainRayActor"
    ),
}


def configure_actor() -> None:
    original = TrainerSpec.create.__func__
    if getattr(original, "_spindle_actor_spec", False):
        return

    def create(cls: type, config: object) -> object:
        spec = original(cls, config)
        if spec.worker_class in ACTOR_CLASSES:
            return spec.model_copy(
                update={"worker_class": ACTOR_CLASSES[spec.worker_class]}
            )
        return spec

    create._spindle_actor_spec = True
    TrainerSpec.create = classmethod(create)


async def initialize_trainer(
    args: AllConfig,
) -> tuple[object, TrainerControllerInitRequest]:
    configs = compute_trainer_configs(args)
    (actor,) = [config for config in configs if config.role == ACTOR_ROLE]
    handles = create_trainer_handles(
        args, trainer_configs=configs, capability=compute_backend_capability(args)
    )
    trainer = handles[actor.trainer_id]
    return trainer, TrainerControllerInitRequest.from_args(args, trainer=actor)


def replay_args(args: AllConfig) -> Namespace:
    values = dict(args) | args.raw_megatron.base_args
    config = load_hf_config(args.hf_checkpoint)
    text_config = getattr(config, "text_config", None)
    values["vocab_size"] = getattr(text_config or config, "vocab_size", None)
    return Namespace(**values)


class AdapterBridge:
    def __init__(self, bridge: MilesBackend, args: AllConfig) -> None:
        self.bridge = bridge
        self.args = args
        self.slots = {}
        config = load_hf_config(args.hf_checkpoint).to_dict()
        self.fingerprint = base_model_fingerprint(config)
        bridge.lora_layout = get_hf_lora_targets(config)

    def __getattr__(self, name: str) -> object:
        return getattr(self.bridge, name)

    def fields(self, rank: int, alpha: float) -> dict[str, object]:
        return dict(
            base_model=self.args.hf_checkpoint,
            lora_rank=rank,
            lora_alpha=alpha,
            lora_type=self.args.lora_type,
            experts_shared_outer_loras=self.args.experts_shared_outer_loras,
            base_model_fingerprint=self.fingerprint,
        )

    async def load_slot(
        self,
        slot: int,
        rank: int,
        alpha: float,
        *,
        ckpt_path: str | None = None,
        load_optimizer: bool = True,
        seed: int | None = None,
    ) -> dict[str, object] | None:
        source = None
        if ckpt_path is not None:
            source = dict(
                path=ckpt_path,
                load_optimizer=load_optimizer,
                parametrization_fields=self.fields(rank, alpha),
            )
        result = await self.bridge.load_slot(
            slot,
            rank,
            alpha,
            source=source,
            **({"seed": seed} if seed is not None and source is None else {}),
        )
        if result is None:
            self.slots[slot] = (rank, alpha)
        return result

    async def unload_slot(self, slot: int) -> dict[str, object] | None:
        result = await self.bridge.unload_slot(slot)
        if result is None:
            self.slots.pop(slot)
        return result

    async def save_slot(
        self, slot: int, path: str, *, include_optimizer: bool = True
    ) -> Path:
        """Write the slot under ``path``'s parent and return Miles' uncommitted directory."""
        target = Path(path)
        rank, alpha = self.slots[slot]
        fields = self.fields(rank, alpha)
        if include_optimizer:
            written = await self.bridge.save_slot(
                slot, str(target.parent), target.name, "spindle", fields
            )
        else:
            results = await self.bridge.trainer._execute_slots(
                "save_slot_weights",
                slot=slot,
                root=str(target.parent),
                name=target.name,
                parametrization_fields=fields,
            )
            written = results[0]
        return Path(written.path)

    async def export_slot(self, slot: int, rank: int, alpha: float, path: str) -> Path:
        target = Path(path)
        written = await self.bridge.export_slot(
            slot, str(target.parent), target.name, "spindle", self.fields(rank, alpha)
        )
        return Path(written.path)

    async def capture_slot_checkpoint(
        self, slot: int, snapshot_id: str, *, include_optimizer: bool = True
    ) -> dict[str, Any]:
        rank, alpha = self.slots[slot]
        return await self.bridge.capture_slot_checkpoint(
            slot,
            snapshot_id,
            self.fields(rank, alpha),
            include_optimizer=include_optimizer,
        )

    async def persist_slot_checkpoint(
        self,
        snapshot_id: str,
        directory: str,
        *,
        cross_node: bool = False,
        timeout: float | None = None,
    ) -> str:
        return await self.bridge.persist_slot_checkpoint(
            snapshot_id,
            directory,
            timeout=timeout,
            cross_node=cross_node,
        )

    async def drop_slot_checkpoint(self, snapshot_id: str) -> None:
        await self.bridge.drop_slot_checkpoint(snapshot_id)

    async def capture_sampler_snapshot(
        self, slot: int, rank: int, alpha: float, capture_id: str
    ) -> dict[str, object] | None:
        results = await self.bridge.trainer._execute_slots(
            "capture_sampler_snapshot",
            slot=slot,
            capture_id=capture_id,
            parametrization_fields=self.fields(rank, alpha),
        )
        return results[0]

    async def publish_sampler_snapshot(
        self,
        capture_id: str,
        model_id: str,
        publish_version: int,
        bulletin_root: str,
        bulletin_volume: str | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        await self.bridge.trainer.execute_slot_rank0(
            "publish_sampler_snapshot",
            timeout=timeout,
            capture_id=capture_id,
            model_id=model_id,
            publish_version=publish_version,
            bulletin_root=bulletin_root,
            bulletin_volume=bulletin_volume,
        )
