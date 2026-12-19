"""Check real `claim_model` + `model_lost` runs against spec/scoped_assignment.spock."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from spindle.control_plane import ControlPlane
from spindle.control_plane.records import PlacementRecord
from spindle.errors import ModelLost
from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal.scoped_assignment import claim_model
from tests.spock_trace import Recorder

MODELS = ("m1", "m2", "m3")


class _Registry:
    def __init__(self) -> None:
        self.values: dict[str, object] = {"routes": [{}, {"url": "https://latest"}]}
        self.get = SimpleNamespace(aio=self._read)
        self.put = SimpleNamespace(aio=self._write)

    async def _read(self, key: str) -> object | None:
        return self.values.get(key)

    async def _write(self, key: str, value: object) -> None:
        self.values[key] = value


def test_scoped_assignment_runs_conform_to_the_spec(tmp_path: Path) -> None:
    async def run() -> Recorder:
        recorder = Recorder()
        kv = InMemoryKeyValueStore()
        registry = _Registry()
        created: set[str] = set()
        trainer_boot: int | None = None
        displaced_healthy = False

        def active_instance() -> SimpleNamespace | None:
            if trainer_boot is None:
                return None
            return SimpleNamespace(
                instance_id="trainer-0",
                boot_id=f"boot-{trainer_boot}",
                terminal=False,
            )

        async def active_instances(_definition_id: str) -> list[SimpleNamespace]:
            inst = active_instance()
            return [inst] if inst is not None else []

        async def get_instance(instance_id: str) -> SimpleNamespace | None:
            assert instance_id == "trainer-0"
            return active_instance()

        async def spawn_instance(_definition_id: str) -> None:
            nonlocal trainer_boot
            trainer_boot = 0

        engines = SimpleNamespace(
            active_instances=active_instances,
            get_instance=get_instance,
            spawn_instance=spawn_instance,
        )

        async def snapshot() -> dict[str, object]:
            values = dict(await kv.list_items(""))
            demand = sorted(
                m for m in MODELS if f"trainer_demand:{m}" in values
            )
            retired = sorted(
                m for m in MODELS if registry.values.get(f"retired:{m}") is True
            )
            state: dict[str, object] = {
                "slot": registry.values.get("slot:0"),
                "retired": retired,
                "demand": demand,
                "trainer_boot": trainer_boot,
                "created": sorted(created),
                "displaced_healthy": displaced_healthy,
            }
            for m in MODELS:
                raw = values.get(f"placement:{m}")
                if isinstance(raw, dict):
                    boot_str = str(raw["engine_boot_id"])
                    state[f"placed_boot[{m}]"] = int(boot_str.removeprefix("boot-"))
                else:
                    state[f"placed_boot[{m}]"] = None
            return state

        async def log(action: str | None = None, *args: object) -> None:
            recorder.log(await snapshot(), action, *args)

        await log()

        # 1. Create and claim m1, then place m1 on boot 0.
        created.add("m1")
        await kv.put("trainer_demand:m1", {"model_id": "m1"})
        await log("create_model", "m1")

        await claim_model(registry, kv, engines, "def", "m1")
        await log("claim_model", "m1")

        placement_m1 = PlacementRecord(
            model_id="m1",
            engine_definition_id="def",
            engine_instance_id="trainer-0",
            engine_boot_id="boot-0",
            placed_at=1.0,
        )
        await kv.put("placement:m1", placement_m1.model_dump(mode="json"))
        await log("place_model", "m1")

        # 2. ContainerStop restarts trainer into boot 1; ControlPlane reports ModelLost.
        trainer_boot = 1
        await log("trainer_restart")

        plane = ControlPlane(kv, engines)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ModelLost):
            await plane._live_instance(placement_m1)
        await log("report_loss", "m1")

        # 3. Create m2; simulate a partial failure inside claim_model that retires m1
        # before writing slot:0, then retry claim_model(m2) cleanly.
        created.add("m2")
        await kv.put("trainer_demand:m2", {"model_id": "m2"})
        await log("create_model", "m2")

        real_put = registry.put.aio

        async def fail_on_slot(key: str, value: object) -> None:
            if key == "slot:0":
                raise RuntimeError("transient dict write failure")
            await real_put(key, value)

        registry.put = SimpleNamespace(aio=fail_on_slot)
        with pytest.raises(RuntimeError, match="transient dict write failure"):
            await claim_model(registry, kv, engines, "def", "m2")
        registry.put = SimpleNamespace(aio=real_put)
        await log("claim_partial_retire", "m2")

        await claim_model(registry, kv, engines, "def", "m2")
        await log("claim_model", "m2")

        # m1 is retired and cannot reclaim slot:0.
        with pytest.raises(ValueError, match="replaced"):
            await claim_model(registry, kv, engines, "def", "m1")

        # 4. Trainer terminates; fresh model m3 claims slot:0 and spawns a new trainer.
        trainer_boot = None
        await log("trainer_terminate")

        created.add("m3")
        await kv.put("trainer_demand:m3", {"model_id": "m3"})
        await log("create_model", "m3")

        await claim_model(registry, kv, engines, "def", "m3")
        await log("claim_model", "m3")
        return recorder

    recorder = asyncio.run(run())
    recorder.check(
        "scoped_assignment.spock", "fixed", tmp_path / "scoped_assignment.ndjson"
    )
