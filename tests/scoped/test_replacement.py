import asyncio
from types import SimpleNamespace

import pytest

from spindle.providers.modal.scoped_assignment import claim_model


class Registry:
    def __init__(self, values):
        self.values = values
        self.get = SimpleNamespace(aio=self.read)
        self.put = SimpleNamespace(aio=self.write)

    async def read(self, key):
        return self.values.get(key)

    async def write(self, key, value):
        self.values[key] = value


def test_replacement_requires_confirmed_loss_and_fences_previous_model():
    async def check():
        values = {
            "routes": [{}, {"url": "latest"}],
            "trainer_demand:a": {},
            "trainer_demand:b": {},
        }
        registry = Registry(values)
        active = []
        deleted = []

        async def instances(_):
            return list(active)

        async def spawn(_):
            active.append("trainer")

        async def delete(key):
            deleted.append(key)

        engines = SimpleNamespace(active_instances=instances, spawn_instance=spawn)

        async def get(key):
            return values.get(key)

        kv = SimpleNamespace(delete=delete, get=get)
        await claim_model(registry, kv, engines, "engine", "a")
        await claim_model(registry, kv, engines, "engine", "a")
        assert len(active) == 1
        with pytest.raises(ValueError, match="already active"):
            await claim_model(registry, kv, engines, "engine", "b")
        assert values["slot:0"] == "a"
        active.clear()  # Provider has confirmed the trainer invocation ended.
        await claim_model(registry, kv, engines, "engine", "b")
        assert values["slot:0"] == "b" and deleted == ["trainer_demand:a"]
        assert len(active) == 1
        with pytest.raises(ValueError, match="replaced"):
            await claim_model(registry, kv, engines, "engine", "a")

    asyncio.run(check())


def test_retry_after_spawn_failure_keeps_assignment():
    async def check():
        registry = Registry({"routes": [{}, {"url": "latest"}], "trainer_demand:a": {}})
        attempts = []

        async def instances(_):
            return []

        async def spawn(_):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("provider unavailable")

        engines = SimpleNamespace(active_instances=instances, spawn_instance=spawn)
        with pytest.raises(RuntimeError):
            await claim_model(
                registry, SimpleNamespace(get=registry.read), engines, "engine", "a"
            )
        await claim_model(
            registry, SimpleNamespace(get=registry.read), engines, "engine", "a"
        )
        assert registry.values["slot:0"] == "a"

    asyncio.run(check())


def test_old_creation_retry_cannot_resurrect_a_placed_model():
    async def check():
        registry = Registry({"slot:0": "a", "placement:a": {"engine": "dead"}})

        async def instances(_):
            return []

        async def spawn(_):
            raise AssertionError("must not resurrect lost model")

        engines = SimpleNamespace(active_instances=instances, spawn_instance=spawn)
        with pytest.raises(ValueError, match="trainer was lost"):
            await claim_model(
                registry, SimpleNamespace(get=registry.read), engines, "engine", "a"
            )

    asyncio.run(check())
