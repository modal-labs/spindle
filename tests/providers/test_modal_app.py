import asyncio
import contextlib
import importlib
import json
import subprocess
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import modal
import pytest
from stitch import AdapterRejectedError, ModeConflictError
from stitch.engine import AdapterStage

from spindle.control_plane.deployments import mark_registry_changed
from spindle.control_plane.keys import model_key, placement_key, trainer_demand_key
from spindle.control_plane.records import ModelRecord
from spindle.configuration import BaseConfig
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.errors import RecordNotFound, RequestRejected
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.lora_server import create_app
from spindle.providers import SamplingTaskStatus
from spindle.providers.local import InMemoryKeyValueStore, InMemorySessionKeyValueStores
from spindle.providers.modal.sampling import ModalSamplingTaskPlatform, call_key
from spindle.stability import InMemoryCaptureStore
from tests.support import RoutedTestStore
from spindle.providers.modal import fft_pool
from spindle.providers.modal.capacity import gpu_label, gpu_wait
from spindle.providers.modal.engines import EngineInstanceRecord
from spindle.providers.modal.fft_pool import FFTPoolSpec
from spindle.providers.modal.lora_pool import LoraPoolSpec
from spindle.providers.modal.sampler_storage import ModalSamplerStorage
from spindle.weight_sync.types import VersionRef


def definition_id(preset):
    return DeploymentConfig.create(load(config_path(preset))).definition_id


FULL_DEFINITION = definition_id("qwen35-9b-fft-64k")
LORA_DEFINITION = definition_id("qwen35-9b-lora-16k")


def register_recipes(modal_app, store, *definitions):
    """Seed the frontend registry and load it into its cache."""

    async def seed():
        for definition in definitions:
            await store.put(definition.name, definition.model_dump(mode="json"))
        await modal_app.DEPLOYMENTS._reload()

    asyncio.run(seed())


@pytest.fixture(autouse=True)
def reset_lora_pool_cache(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    store = InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "deployment_kv", lambda: store)
    shared = InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(shared))
    monkeypatch.setattr(modal_app.DEPLOYMENTS, "_version_store", None)
    monkeypatch.setattr(modal_app, "_lora_pool_gateways", {})
    monkeypatch.setattr(modal_app, "_lora_pool_checks", {})
    monkeypatch.setattr(modal_app, "_adapter_publishes", {})
    monkeypatch.setattr(modal_app, "_weights_ready", set())
    monkeypatch.setattr(modal_app, "_route_dimensions", {})
    monkeypatch.setattr(modal_app, "_weights_starts", {})
    register_recipes(
        modal_app,
        store,
        *[
            DeploymentConfig.create(load(config_path(name)))
            for name in ("qwen35-9b-fft-64k", "qwen35-9b-lora-16k")
        ],
    )


def recorded_pools(*specs: LoraPoolSpec) -> InMemoryKeyValueStore:
    """A registry that `ensure_lora_pool` already filled."""
    registry = InMemoryKeyValueStore()
    for spec in specs:
        asyncio.run(registry.put(f"lora_pool:{spec.app_name}", spec.as_dict()))
    return registry


class SerialEnsure:
    """Runs `ensure_lora_pool` one call at a time, as Modal does."""

    def __init__(self, function: modal.Function) -> None:
        self.function = function
        self.turn = asyncio.Lock()
        self.calls: list[asyncio.Task[str | None]] = []
        self.remote = SimpleNamespace(aio=self.run)
        self.spawn = SimpleNamespace(aio=self.start)

    async def run(self, *args: dict) -> str | None:
        async with self.turn:
            return await self.function.local(*args)

    async def start(self, *args: dict) -> None:
        self.calls.append(asyncio.create_task(self.run(*args)))


class LoraPoolApps:
    """The deployed LoRA pools, for tests of when the frontend deploys and stops them."""

    def __init__(self, registry: InMemoryKeyValueStore, *running: LoraPoolSpec) -> None:
        self.registry = registry
        self.running = {spec.app_name for spec in running}
        self.events: list[str] = []
        self.on_stop: Callable[[LoraPoolSpec], None] = lambda spec: None

    def deploy(self, spec: LoraPoolSpec) -> str:
        if spec.app_name not in self.running:
            self.running.add(spec.app_name)
            self.events.append(f"deploy:{spec.app_name}")
        return f"https://{spec.app_name}"

    def stop(self, spec: LoraPoolSpec) -> None:
        self.on_stop(spec)
        self.running.remove(spec.app_name)
        self.events.append(f"stop:{spec.app_name}")

    async def gateway(self, spec: LoraPoolSpec) -> str:
        if spec.app_name not in self.running:
            raise modal.exception.NotFoundError(spec.app_name)
        return f"https://{spec.app_name}"


@pytest.fixture
def lora_apps(monkeypatch: pytest.MonkeyPatch) -> LoraPoolApps:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    apps = LoraPoolApps(registry, LoraPoolSpec(LORA_DEFINITION))
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "ensure_lora_pool_app", apps.deploy)
    monkeypatch.setattr(modal_app, "stop_lora_pool", apps.stop)
    monkeypatch.setattr(modal_app, "lora_pool_gateway", apps.gateway)
    monkeypatch.setattr(modal_app, "start_run", lambda pool: {"start_id": "new"})
    monkeypatch.setattr(
        modal_app, "ensure_lora_pool", SerialEnsure(modal_app.ensure_lora_pool)
    )
    return apps


def weights_ready(monkeypatch, *definitions):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    monkeypatch.setattr(
        modal_app,
        "_weights_ready",
        {asyncio.run(modal_app._weights_id(d)) for d in definitions},
    )


def test_definitions_come_only_from_the_configured_records() -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    assert {d.name for d in asyncio.run(modal_app.DEPLOYMENTS.definitions())} == {
        FULL_DEFINITION,
        LORA_DEFINITION,
    }


def test_trainer_slots_come_from_the_loaded_recipe() -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION)).recipe
    assert (
        modal_app.trainer_slots(LORA_DEFINITION)
        == recipe.trainer_max_clients_per_instance
    )
    assert modal_app.trainer_slots("unregistered") is None


@pytest.mark.parametrize(
    ("state", "stale", "available"),
    [
        ("starting", False, True),
        ("draining", False, True),
        ("running", False, False),
        ("running", True, True),
    ],
)
def test_transitional_trainer_at_cap_keeps_capacity_pending(
    monkeypatch, state, stale, available
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    module = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    instance = SimpleNamespace(
        definition_id=LORA_DEFINITION,
        state=state,
        revision="stale-rev" if stale else module.trainer_revision(),
        terminal=False,
    )

    async def list_instances():
        return (instance,)

    async def kick(_definition_id: str) -> None:
        return None

    engines = SimpleNamespace(list_instances=list_instances)
    monkeypatch.setattr(
        modal_app, "shared_kv", lambda: RoutedTestStore(InMemoryKeyValueStore())
    )
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(modal_app, "ModalEnginePlatform", lambda *args: engines)
    monkeypatch.setattr(modal_app, "kick_trainer_reconciler", kick)
    module.recipe.trainer_max_instances = 1

    plane = modal_app._plane()
    assert asyncio.run(plane.reconcile_trainers(LORA_DEFINITION)) is available


def test_ensure_pool_deploys_pinned_base_pool(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    deployed = []

    async def ensure(spec: dict) -> str:
        deployed.append(spec)
        await registry.put(f"fft_pool:{FFTPoolSpec(**spec).app_name}", spec)
        return "https://gateway"

    weights_ready(monkeypatch, FULL_DEFINITION)
    monkeypatch.setattr(
        modal_app, "shared_kv", lambda: RoutedTestStore(InMemoryKeyValueStore())
    )
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: registry)
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(
        modal_app,
        "ensure_fft_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=ensure)),
    )
    session = SimpleNamespace(
        engine_definition_id=FULL_DEFINITION,
        model_id=None,
        publish_version=None,
        latest=False,
    )

    async def run() -> None:
        plane = modal_app._plane()
        await plane.ensure_sampling_pool(session)
        await plane.ensure_sampling_pool(session)

    asyncio.run(run())
    base = FFTPoolSpec.base(FULL_DEFINITION)
    assert deployed == [base.as_dict()]
    assert base.version == 0 and not base.latest
    touch = asyncio.run(registry.get(f"fft_pool_touch:{base.app_name}"))
    assert touch["touched_at"] > 0


def test_prepare_model_spawns_sized_latest_pool_for_full_models(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spawned = []

    async def spawn(spec: dict) -> None:
        spawned.append(spec)

    weights_ready(monkeypatch, FULL_DEFINITION)
    monkeypatch.setattr(
        modal_app, "shared_kv", lambda: RoutedTestStore(InMemoryKeyValueStore())
    )
    monkeypatch.setattr(modal_app, "fft_pool_kv", InMemoryKeyValueStore)
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(
        modal_app,
        "ensure_fft_pool",
        SimpleNamespace(spawn=SimpleNamespace(aio=spawn)),
    )

    def model(definition_id: str, spec: dict) -> SimpleNamespace:
        return SimpleNamespace(
            engine_definition_id=definition_id,
            model_id="session:train:0",
            spec=spec,
        )

    async def run() -> None:
        plane = modal_app._plane()
        await plane.prepare_model(
            model(
                FULL_DEFINITION, {"rollout": {"min_containers": 8, "max_containers": 8}}
            )
        )
        await plane.prepare_model(model(FULL_DEFINITION, {}))

    asyncio.run(run())
    assert spawned == [
        FFTPoolSpec(
            FULL_DEFINITION,
            "session:train:0",
            True,
            0,
            min_containers=8,
            max_containers=8,
        ).as_dict(),
        FFTPoolSpec(FULL_DEFINITION, "session:train:0", True, 0).as_dict(),
    ]


@pytest.mark.parametrize(
    ("trainer_state", "spawns_pool"),
    [(None, False), ("stopped", False), ("starting", True), ("running", True)],
)
def test_prepare_model_leaves_lora_pool_to_trainer_boot(
    monkeypatch, trainer_state, spawns_pool
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spawned = []

    async def spawn(spec: dict) -> None:
        spawned.append(spec)

    weights_ready(monkeypatch, LORA_DEFINITION)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(spawn=SimpleNamespace(aio=spawn)),
    )

    async def run() -> None:
        if trainer_state is not None:
            record = EngineInstanceRecord(
                instance_id="engine-a",
                definition_id=LORA_DEFINITION,
                revision="",
                state=trainer_state,
            )
            await registry.put(
                "engine_instance:engine-a", record.model_dump(mode="json")
            )
        await modal_app._plane().prepare_model(
            SimpleNamespace(
                engine_definition_id=LORA_DEFINITION,
                model_id="session:train:0",
                spec={},
            )
        )

    asyncio.run(run())
    pool = LoraPoolSpec(LORA_DEFINITION).as_dict()
    assert spawned == ([pool] if spawns_pool else [])


def weight_downloads(monkeypatch, registry, calls):
    """Stub the detached download; `calls[call_id]` is False once done, or its error."""
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spawned = []

    async def spawn(definition_id: str):
        spawned.append(definition_id)
        call_id = f"fc-{len(spawned)}"

        async def cancel() -> None:
            calls[call_id] = False

        return SimpleNamespace(object_id=call_id, cancel=SimpleNamespace(aio=cancel))

    async def running(call_id: str) -> bool:
        state = calls.get(call_id, True)
        if isinstance(state, Exception):
            raise state
        return state

    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "fft_pool_kv", InMemoryKeyValueStore)
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(
        modal_app,
        "prepare_model_assets",
        SimpleNamespace(spawn=SimpleNamespace(aio=spawn)),
    )
    monkeypatch.setattr(modal_app, "_call_running", running)
    return spawned


def test_requests_join_the_running_weight_download(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spawned = weight_downloads(monkeypatch, InMemoryKeyValueStore(), {})
    pools = []

    async def deploy(spec: dict) -> str:
        pools.append(spec)
        return "https://gateway"

    async def missing(spec):
        raise modal_app.modal.exception.NotFoundError("no pool")

    deploy_stub = SimpleNamespace(
        spawn=SimpleNamespace(aio=deploy), remote=SimpleNamespace(aio=deploy)
    )
    monkeypatch.setattr(modal_app, "ensure_lora_pool", deploy_stub)
    monkeypatch.setattr(modal_app, "ensure_fft_pool", deploy_stub)
    monkeypatch.setattr(modal_app, "lora_pool_gateway", missing)

    async def run() -> None:
        plane = modal_app._plane()
        for definition in (LORA_DEFINITION, FULL_DEFINITION):
            model = SimpleNamespace(
                engine_definition_id=definition, model_id="s:train:0", spec={}
            )
            await plane.prepare_model(model)
            await plane.prepare_model(model)
            await plane.ensure_sampling_pool(base_session(definition))
        assert await modal_app._weights_download(LORA_DEFINITION) is not None

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION, FULL_DEFINITION]
    assert pools == []


def base_session(definition):
    return SimpleNamespace(
        engine_definition_id=definition,
        model_id=None,
        publish_version=None,
        latest=False,
    )


def same_weights_as_lora(monkeypatch) -> str:
    """Deploy a second recipe on the LoRA recipe's base weights."""
    modal_app = importlib.import_module("spindle.providers.modal.app")
    sibling = DeploymentConfig.create(load(config_path("qwen35-9b-lora-64k")))
    assert (
        sibling.asset_path
        == asyncio.run(modal_app.module_for(LORA_DEFINITION)).asset_path
    )
    register_recipes(modal_app, modal_app.deployment_kv(), sibling)
    return sibling.definition_id


def test_recipes_on_the_same_weights_share_one_download(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spawned = weight_downloads(monkeypatch, registry, {})
    sibling = same_weights_as_lora(monkeypatch)

    async def run() -> None:
        first, second = await asyncio.gather(
            modal_app._start_weights_download(LORA_DEFINITION),
            modal_app._start_weights_download(sibling),
        )
        assert first == second
        await registry.put(await modal_app._weights_ready_key(LORA_DEFINITION), 1.0)
        assert await modal_app._weights_are_ready(sibling)

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION]


def test_revisions_of_one_repo_download_one_at_a_time(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    calls = {}
    spawned = weight_downloads(monkeypatch, registry, calls)
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION)).recipe
    other = DeploymentConfig.create(
        BaseConfig(
            **{**vars(recipe), "name": "other-revision", "weights_revision": "abc123"}
        )
    )
    register_recipes(modal_app, modal_app.deployment_kv(), other)

    async def run() -> None:
        first = await modal_app._start_weights_download(LORA_DEFINITION)
        assert await modal_app._start_weights_download(other.definition_id) == first
        assert spawned == [LORA_DEFINITION]
        calls["fc-1"] = False
        await registry.put(await modal_app._weights_ready_key(LORA_DEFINITION), 1.0)
        assert await modal_app._weights_download(other.definition_id) is not None

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION, other.definition_id]


def test_different_drafts_serialize_downloads_of_their_shared_target(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    calls = {}
    spawned = weight_downloads(monkeypatch, registry, calls)
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION)).recipe
    definitions = [
        DeploymentConfig.create(
            BaseConfig(
                **{
                    **vars(recipe),
                    "name": "draft-" + name,
                    "inference_draft_model": "org/" + name,
                    "inference_draft_model_revision": "pinned-revision",
                }
            )
        )
        for name in ["first", "second"]
    ]
    first, second = definitions
    register_recipes(modal_app, modal_app.deployment_kv(), *definitions)

    async def run():
        started = await modal_app._start_weights_download(first.definition_id)
        assert await modal_app._start_weights_download(second.definition_id) == started
        assert spawned == [first.definition_id]
        calls["fc-1"] = False
        await registry.put(await modal_app._weights_ready_key(first.definition_id), 1.0)
        assert not await modal_app._weights_are_ready(second.definition_id)
        assert await modal_app._weights_download(second.definition_id) is not None

    asyncio.run(run())
    assert spawned == [first.definition_id, second.definition_id]


def test_weights_marked_ready_by_an_older_release_are_not_downloaded_again(
    monkeypatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spawned = weight_downloads(monkeypatch, registry, {})
    sibling = same_weights_as_lora(monkeypatch)
    weights = asyncio.run(modal_app.module_for(LORA_DEFINITION)).weights_repo

    async def run() -> None:
        await registry.put(f"model_assets_ready:{LORA_DEFINITION}:{weights}@", 1.0)
        assert await modal_app._start_weights_download(sibling) is None

    asyncio.run(run())
    assert spawned == []


def test_ready_weights_skip_the_download_until_the_revision_changes(
    monkeypatch,
) -> None:
    from spindle.configuration import BaseConfig
    from spindle.deployments import DeploymentConfig

    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spawned = weight_downloads(monkeypatch, registry, {})
    original = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    definition = original

    async def module_for(definition_id):
        return definition

    monkeypatch.setattr(modal_app, "module_for", module_for)

    async def run() -> None:
        nonlocal definition
        await registry.put(await modal_app._weights_ready_key(LORA_DEFINITION), 1.0)
        assert await modal_app._start_weights_download(LORA_DEFINITION) is None
        assert await modal_app._weights_download(LORA_DEFINITION) is None
        assert spawned == []
        definition = DeploymentConfig.create(
            BaseConfig(**{**vars(original.recipe), "weights_revision": "abc123"})
        )
        assert await modal_app._start_weights_download(LORA_DEFINITION) is not None

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION]


def test_failed_weight_download_is_reported_and_restarted(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    calls = {}
    spawned = weight_downloads(monkeypatch, InMemoryKeyValueStore(), calls)

    async def run() -> None:
        await modal_app._start_weights_download(LORA_DEFINITION)
        calls["fc-1"] = RuntimeError("401 Unauthorized")
        with pytest.raises(modal_app.WeightsDownloadFailed, match="401 Unauthorized"):
            await modal_app._weights_download(LORA_DEFINITION)
        assert await modal_app._start_weights_download(LORA_DEFINITION) is not None
        assert await modal_app._weights_download(LORA_DEFINITION) is not None

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION, LORA_DEFINITION]


def test_download_started_by_another_server_is_joined(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    calls = {}
    spawned = weight_downloads(monkeypatch, registry, calls)
    key = asyncio.run(modal_app._weights_call_key(LORA_DEFINITION))
    spawn = modal_app.prepare_model_assets.spawn.aio

    async def racing_spawn(definition_id: str):
        await registry.put(key, {"call_id": "fc-other", "started_at": 50.0})
        return await spawn(definition_id)

    modal_app.prepare_model_assets.spawn.aio = racing_spawn

    async def run() -> None:
        assert await modal_app._start_weights_download(LORA_DEFINITION) == 50.0
        assert (await registry.get(key))["call_id"] == "fc-other"

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION]
    assert calls == {"fc-1": False}


@pytest.mark.parametrize(
    ("outcome", "running"),
    [
        (TimeoutError(), True),
        (modal.exception.ConnectionError("blip"), True),
        (modal.exception.OutputExpiredError(), False),
        (None, False),
    ],
)
def test_call_running_treats_poll_errors_as_still_running(outcome, running) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    call = AsyncMock()
    call.get.aio.side_effect = outcome
    with patch.object(modal.FunctionCall, "from_id", return_value=call):
        assert asyncio.run(modal_app._call_running("fc-1")) is running
    call.get.aio.side_effect = RuntimeError("401 Unauthorized")
    with patch.object(modal.FunctionCall, "from_id", return_value=call):
        with pytest.raises(RuntimeError):
            asyncio.run(modal_app._call_running("fc-1"))


def test_trainers_wait_for_the_weight_download(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    weight_downloads(monkeypatch, InMemoryKeyValueStore(), {})
    expected_revision = asyncio.run(
        modal_app.module_for(LORA_DEFINITION)
    ).trainer_revision()
    reconciled = []
    completed = []

    async def pending():
        return {LORA_DEFINITION: "token"}

    async def reconcile(*args, **kwargs):
        reconciled.append((args[2], kwargs["revision"], kwargs["scale_up"]))

    async def complete(definition_id, token):
        completed.append(definition_id)

    async def nothing(*args):
        return {}

    monkeypatch.setattr(modal_app.modal, "current_function_call_id", lambda: "fc-r")
    monkeypatch.setattr(modal_app, "pending_reconciliations", pending)
    monkeypatch.setattr(modal_app, "reconcile_trainers", reconcile)
    monkeypatch.setattr(modal_app, "complete_reconcile", complete)
    monkeypatch.setattr(modal_app, "release_reconcile_call", nothing)
    monkeypatch.setattr(modal_app, "kick_trainer_reconciler", nothing)

    asyncio.run(modal_app.trainer_reconciler.local())
    assert (reconciled, completed) == (
        [(LORA_DEFINITION, expected_revision, False)],
        [LORA_DEFINITION],
    )
    weights_ready(monkeypatch, LORA_DEFINITION)
    asyncio.run(modal_app.trainer_reconciler.local())
    assert reconciled == [
        (LORA_DEFINITION, expected_revision, False),
        (LORA_DEFINITION, expected_revision, True),
    ]


def test_start_weights_download_kicks_reconciler_and_refreshes_registry(
    monkeypatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spawned = weight_downloads(monkeypatch, registry, {})
    kicked = []

    async def kick(definition_id: str) -> None:
        kicked.append(definition_id)

    monkeypatch.setattr(modal_app, "kick_trainer_reconciler", kick)
    monkeypatch.setattr(modal_app.DEPLOYMENTS, "_version_store", None)

    async def run() -> None:
        original = await modal_app.module_for(LORA_DEFINITION)
        updated = DeploymentConfig.create(
            BaseConfig(**{**vars(original.recipe), "weights_revision": "rev-new"})
        )
        await modal_app.deployment_kv().put(
            updated.name, updated.model_dump(mode="json")
        )
        await mark_registry_changed(modal_app.shared_kv())
        # Within VERSION_CHECK_S, check=True still sees the updated weights_revision.
        assert await modal_app.start_weights_download.local(LORA_DEFINITION) is True
        assert (
            await modal_app.module_for(LORA_DEFINITION)
        ).recipe.weights_revision == "rev-new"

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION]
    assert kicked == [LORA_DEFINITION]


def test_prepare_model_assets_kicks_all_siblings_sharing_weights(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    sibling = same_weights_as_lora(monkeypatch)
    other = DeploymentConfig.create(load(config_path("qwen3-8b-lora-32k")))
    register_recipes(modal_app, modal_app.deployment_kv(), other)
    kicked = []

    async def commit() -> None:
        return None

    async def kick(definition_id: str) -> None:
        kicked.append(definition_id)

    monkeypatch.setattr(
        "spindle.providers.modal.app.snapshot_download", lambda **_: None
    )
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app,
        "model_assets",
        SimpleNamespace(commit=SimpleNamespace(aio=commit)),
    )
    monkeypatch.setattr(modal_app, "kick_trainer_reconciler", kick)

    asyncio.run(modal_app.prepare_model_assets.local(LORA_DEFINITION))
    assert set(kicked) == {LORA_DEFINITION, sibling}
    assert FULL_DEFINITION not in kicked
    assert other.definition_id not in kicked


@pytest.mark.parametrize("preset", ["qwen35-9b-lora-16k", "qwen35-35b-a3b-fft-64k"])
def test_spawn_engine_with_revision_snapshots_config_once(monkeypatch, preset) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    first = DeploymentConfig.create(load(config_path(preset)))
    second = first.model_copy(deep=True)
    second.recipe.trainer_env = {**second.recipe.trainer_env, "BUMP": "1"}
    configs = iter([first, second])
    spawned = []

    async def module_for(_definition_id: str):
        return next(configs)

    async def no_error(_definition_id: str):
        return None

    async def spawn(instance_id: str, config_json: str, frontend_app_id: str):
        spawned.append((instance_id, config_json, frontend_app_id))
        return SimpleNamespace(object_id="fc-1")

    monkeypatch.setattr(modal_app, "module_for", module_for)
    monkeypatch.setattr(modal_app, "deployment_error", no_error)
    monkeypatch.setattr(modal_app, "current_app_id", lambda: "ap-frontend")
    monkeypatch.setattr(
        modal.Function,
        "from_name",
        lambda *_a, **_kw: SimpleNamespace(spawn=SimpleNamespace(aio=spawn)),
    )

    call_id, revision = asyncio.run(
        modal_app._spawn_engine_with_revision(first.definition_id, "engine-1")
    )
    assert call_id == "fc-1"
    assert revision == first.trainer_revision()
    [(instance_id, config_json, frontend_app_id)] = spawned
    assert (instance_id, frontend_app_id) == ("engine-1", "ap-frontend")
    config = json.loads(config_json)
    assert not config.keys() & {"sampler_handles_affinity", "stitch_lora_pool"}
    assert DeploymentConfig.model_validate(config).trainer_revision() == revision


@pytest.mark.parametrize("downloading", [True, False])
def test_execute_sample_waits_for_weights_and_deploys_the_base_pool(
    monkeypatch, downloading
) -> None:
    # Without a download in flight, the pool can still be missing: ensure_pool
    # skipped it while weights downloaded, and the download finished since.
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    events = []

    async def start(definition_id: str) -> float | None:
        if not downloading or "wait" in events:
            return None
        await registry.put(
            await modal_app._weights_call_key(definition_id),
            {
                "call_id": "fc-1",
                "started_at": 1.0,
                "weights": await modal_app._weights_id(definition_id),
            },
        )
        return 1.0

    async def finished():
        events.append("wait")

    async def ensure(spec: dict) -> str:
        events.append("deploy")
        return "https://gateway"

    async def gateway(spec: FFTPoolSpec) -> str:
        return "https://gateway"

    async def sample(task, gateway, **_):
        events.append("sample")
        return {}

    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-a")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-a")
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "_start_weights_download", start)
    call = SimpleNamespace(get=SimpleNamespace(aio=finished))
    monkeypatch.setattr(
        modal_app,
        "ensure_fft_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=ensure)),
    )
    monkeypatch.setattr(modal_app, "pool_gateway", gateway)
    monkeypatch.setattr(modal_app, "fft_pool_kv", InMemoryKeyValueStore)
    monkeypatch.setattr(modal_app, "sample_task", sample)
    with patch.object(modal.FunctionCall, "from_id", return_value=call):
        asyncio.run(modal_app.execute_sample.local(base_task(FULL_DEFINITION)))
    assert events == (["wait"] if downloading else []) + ["deploy", "sample"]


def base_task(definition):
    return {
        "engine_definition_id": definition,
        "model_id": None,
        "publish_version": None,
        "latest": False,
    }


def test_prepare_model_assets_marks_weights_ready_after_commit(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    events = []

    def download(*, repo_id: str, revision: str | None, local_dir: str) -> None:
        events.append(("download", repo_id, revision, local_dir))

    async def commit() -> None:
        events.append(("commit",))

    monkeypatch.setattr("spindle.providers.modal.app.snapshot_download", download)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app,
        "model_assets",
        SimpleNamespace(commit=SimpleNamespace(aio=commit)),
    )

    asyncio.run(modal_app.prepare_model_assets.local(FULL_DEFINITION))

    definition = asyncio.run(modal_app.module_for(FULL_DEFINITION))
    assert events == [
        ("download", definition.model, None, definition.asset_path),
        ("commit",),
    ]
    key = asyncio.run(modal_app._weights_ready_key(FULL_DEFINITION))
    assert asyncio.run(registry.get(key))


def test_ensure_pool_sizes_latest_pool_from_model_rollout_config(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    kv = InMemoryKeyValueStore()
    registry = InMemoryKeyValueStore()
    deployed = []

    async def ensure(spec: dict) -> str:
        deployed.append(spec)
        await registry.put(f"fft_pool:{FFTPoolSpec.from_dict(spec).app_name}", spec)
        return "https://gateway"

    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(kv))
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: registry)
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(
        modal_app,
        "ensure_fft_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=ensure)),
    )
    model_id = "session:train:0"
    model = ModelRecord(
        model_id=model_id,
        session_id="session",
        model_seq_id=0,
        engine_definition_id=FULL_DEFINITION,
        spec={"rollout": {"min_containers": 2, "max_containers": 8}},
        created_at=1.0,
    )

    def session(latest: bool, version: int) -> SimpleNamespace:
        return SimpleNamespace(
            engine_definition_id=FULL_DEFINITION,
            model_id=model_id,
            publish_version=version,
            latest=latest,
        )

    async def run() -> None:
        await kv.put(model_key(model_id), model.model_dump(mode="json"))
        plane = modal_app._plane()
        await plane.ensure_sampling_pool(session(True, 0))
        await plane.ensure_sampling_pool(session(True, 0))
        await plane.ensure_sampling_pool(session(False, 3))

    asyncio.run(run())
    assert deployed == [
        FFTPoolSpec(
            FULL_DEFINITION, model_id, True, 0, min_containers=2, max_containers=8
        ).as_dict(),
        FFTPoolSpec(FULL_DEFINITION, model_id, False, 3).as_dict(),
    ]


def test_execute_sample_routes_base_session_without_version(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    specs = []

    async def gateway(spec: FFTPoolSpec) -> str:
        specs.append(spec)
        return "https://gateway"

    async def sample(task, gateway, **_):
        return {"gateway": gateway, "version": task["publish_version"]}

    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-a")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-a")
    weights_ready(monkeypatch, FULL_DEFINITION)
    pools = InMemoryKeyValueStore()
    base = FFTPoolSpec.base(FULL_DEFINITION)
    asyncio.run(pools.put(f"fft_pool:{base.app_name}", base.as_dict()))
    monkeypatch.setattr(modal_app, "pool_gateway", gateway)
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: pools)
    monkeypatch.setattr(modal_app, "sample_task", sample)
    task = {
        "engine_definition_id": FULL_DEFINITION,
        "model_id": None,
        "publish_version": None,
        "latest": False,
    }
    assert asyncio.run(modal_app.execute_sample.local(task)) == {
        "gateway": "https://gateway",
        "version": None,
    }
    assert specs == [FFTPoolSpec.base(FULL_DEFINITION)]


@pytest.mark.parametrize("legacy", [True, False])
def test_frontend_picks_ranks_only_for_samplers_registered_before_sidecar_affinity(
    monkeypatch, legacy: bool
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    row = DeploymentConfig.create(load(config_path("qwen35-35b-a3b-fft-64k")))
    saved = row.model_dump(mode="json")
    if legacy:
        del saved["sampler_handles_affinity"]
    definition = DeploymentConfig.from_registry(saved)
    pool = modal_app.SamplerPool(definition, "https://gateway", False, AsyncMock())
    monkeypatch.setattr(modal_app, "_sampler_pool", AsyncMock(return_value=pool))
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        meta = {"finish_reason": "stop", "output_token_logprobs": [[-0.1, 5]]}
        return httpx.Response(200, json={"meta_info": meta})

    monkeypatch.setattr(modal_app, "proxy_auth_headers", dict)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(modal_app, "_pool_http_client", lambda: client)

    def ranks(request_id: str, **payload) -> list[int | None]:
        sent.clear()
        task = {
            **base_task(row.definition_id),
            "request_id": request_id,
            "sampling_session_id": "sample-a",
            "payload": {
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]},
                "sampling_params": {"max_tokens": 1, "seed": 10},
                **payload,
            },
        }
        asyncio.run(modal_app.execute_sample.local(task))
        return [body.get("routed_dp_rank") for body in sent]

    independent = ranks("independent")
    grouped = ranks("grouped", num_samples=4)
    keyed = ranks("keyed", cache_affinity_key="trajectory")
    asyncio.run(client.aclose())
    assert independent == [None]
    if legacy:
        assert len(set(grouped)) == 1
        assert grouped[0] in range(row.sampler_ranks)
        assert keyed[0] in range(row.sampler_ranks)
    else:
        assert grouped + keyed == [None] * 5


@pytest.mark.parametrize(
    "error",
    [RequestRejected("prompt leaves no room"), ValueError("bad sampler reply")],
)
def test_execute_sample_returns_rejections_and_raises_the_rest_for_modal_to_retry(
    monkeypatch, error: Exception
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")

    async def gateway(spec: FFTPoolSpec) -> str:
        return "https://gateway"

    async def sample(task, gateway, **_):
        raise error

    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-a")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-a")
    weights_ready(monkeypatch, FULL_DEFINITION)
    pools = InMemoryKeyValueStore()
    base = FFTPoolSpec.base(FULL_DEFINITION)
    asyncio.run(pools.put(f"fft_pool:{base.app_name}", base.as_dict()))
    monkeypatch.setattr(modal_app, "pool_gateway", gateway)
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: pools)
    monkeypatch.setattr(modal_app, "sample_task", sample)
    run = modal_app.execute_sample.local(base_task(FULL_DEFINITION))
    if isinstance(error, RequestRejected):
        assert asyncio.run(run) == {
            "type": "sample_rejected",
            "error": "prompt leaves no room",
        }
    else:
        with pytest.raises(ValueError, match="bad sampler reply"):
            asyncio.run(run)


def test_execute_sample_routes_lora_models_to_shared_pool(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    ensured = []
    specs = []

    async def ensure(spec: dict) -> str:
        ensured.append(spec)
        return "https://gateway"

    async def gateway(spec: LoraPoolSpec) -> str:
        specs.append(spec)
        return "https://gateway"

    exported_stats = {}

    @contextmanager
    def trace(task, stats):
        yield
        exported_stats.update(stats)

    monkeypatch.setattr(modal_app, "sample_trace", trace)

    async def sample(task, gateway, *, stats, **_):
        stats.update(
            prompt_tokens=7,
            generated_tokens=11,
            version_served_start=3,
            version_served_end=3,
        )
        return {"gateway": gateway, "model_id": task["model_id"]}

    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-a")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-a")
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=ensure)),
    )
    monkeypatch.setattr(modal_app, "lora_pool_gateway", gateway)
    registry = recorded_pools(LoraPoolSpec(LORA_DEFINITION))
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "sample_task", sample)
    task = {
        "engine_definition_id": LORA_DEFINITION,
        "model_id": "model-a",
        "publish_version": 3,
        "latest": False,
    }

    assert asyncio.run(modal_app.execute_sample.local(task)) == {
        "gateway": "https://gateway",
        "model_id": "model-a",
    }
    expected = LoraPoolSpec(LORA_DEFINITION)
    assert ensured == []
    assert specs == [expected]

    assert exported_stats == {
        "pool_app_name": expected.app_name,
        "prompt_tokens": 7,
        "generated_tokens": 11,
        "version_served_start": 3,
        "version_served_end": 3,
    }


@pytest.mark.parametrize("stitch", [True, False])
def test_ensure_lora_pool_deploys_the_kind_of_pool_its_config_asks_for(
    monkeypatch, stitch: bool
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    config = DeploymentConfig.create(load(config_path(LORA_DEFINITION)))
    # An earlier release saved the config, and this deploy did not change it.
    config.stitch_lora_pool = stitch
    configs = InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "deployment_kv", lambda: configs)
    register_recipes(modal_app, configs, config)
    registry = InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app, "ensure_lora_pool_app", lambda pool: f"https://{pool.app_name}"
    )
    run = {"control_url": "https://control", "start_id": "start-1"}
    monkeypatch.setattr(modal_app, "start_run", lambda pool: run)

    # Trainers always ask for a Stitch pool.
    request = LoraPoolSpec(LORA_DEFINITION).as_dict()
    gateway = asyncio.run(modal_app.ensure_lora_pool.local(request))

    spec = LoraPoolSpec(LORA_DEFINITION, stitch=stitch)
    assert gateway == f"https://{spec.app_name}"
    [(key, record)] = asyncio.run(registry.list_items(""))
    assert key == f"lora_pool:{spec.app_name}"
    assert record.pop("touched_at") > 0
    assert record == spec.as_dict() | (run if stitch else {})


def test_samples_missing_a_version_share_one_publication(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = LoraPoolSpec(LORA_DEFINITION)
    registry = recorded_pools(spec)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    published = []

    async def publish(run: dict, identity: str) -> None:
        published.append(identity)
        await asyncio.sleep(0.01)

    monkeypatch.setattr(modal_app, "publish_snapshot_async", publish)

    async def run() -> None:
        first = "model-a/weight_v000001"
        waiting = [
            asyncio.create_task(modal_app._stage_adapter(spec, first)) for _ in range(8)
        ]
        await asyncio.sleep(0)
        waiting[0].cancel()
        await asyncio.gather(
            *waiting[1:], modal_app._stage_adapter(spec, "model-a/weight_v000002")
        )
        assert published == [first, "model-a/weight_v000002"]
        # A replica that lost the version later needs a new publication.
        await modal_app._stage_adapter(spec, first)
        assert published[2:] == [first]

    asyncio.run(run())
    assert modal_app._adapter_publishes == {}


@pytest.mark.parametrize(
    ("error", "ensures"),
    [
        (ModeConflictError("start_id is not current"), True),
        (AdapterRejectedError("replica failed to copy"), False),
        (None, True),
    ],
)
def test_a_replaced_run_is_started_again_before_the_sample_retries(
    monkeypatch, error: Exception | None, ensures: bool
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = LoraPoolSpec(LORA_DEFINITION)
    registry = recorded_pools(spec) if error else InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app, "publish_snapshot_async", AsyncMock(side_effect=error)
    )
    ensure = AsyncMock()
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=ensure)),
    )
    asyncio.run(modal_app._stage_adapter(spec, "model-a/weight_v000001"))
    assert [call.args for call in ensure.await_args_list] == (
        [(spec.as_dict(),)] if ensures else []
    )


def test_latest_samples_share_only_reads_started_after_they_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    definition = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    task = {"model_id": "model-a", "publish_version": 1, "latest": True}
    started, release = asyncio.Event(), asyncio.Event()
    observed: list[int] = []
    committed = 2

    async def read_file(_: str) -> AsyncIterator[bytes]:
        observed.append(committed)
        pointer = VersionRef("model-a", committed).identity.encode()
        started.set()
        await release.wait()
        yield pointer

    volume = Mock(spec=modal.Volume)
    volume.read_file.aio = read_file
    monkeypatch.setattr(modal_app, "sampler_storage", ModalSamplerStorage(volume))

    async def run() -> None:
        nonlocal committed
        before = asyncio.gather(
            *(modal_app._follow_published_version(task, definition) for _ in range(50))
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        committed = 3
        after = asyncio.gather(
            *(modal_app._follow_published_version(task, definition) for _ in range(50))
        )
        release.set()
        assert {r["publish_version"] for r in await before} == {2}
        assert {r["publish_version"] for r in await after} == {3}

    asyncio.run(run())
    assert observed == [2, 3]


@pytest.mark.parametrize("api", ["sample", "openai"])
def test_a_latest_client_gets_the_new_version_when_the_trainer_could_not_announce_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = LoraPoolSpec(LORA_DEFINITION)
    registry = recorded_pools(spec)
    committed, staged = tmp_path / "bulletin", tmp_path / "staged"
    source = tmp_path / "source"
    source.mkdir()
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        (source / name).write_text("{}")

    def commit(version: int) -> str:
        ref = VersionRef("model-a", version)
        SnapshotBulletin(committed).publish(ref, source)
        return ref.identity

    adapters = AdapterStage(staged, committed, reload=lambda: None)

    async def stage(run: dict, identity: str) -> None:
        errors = adapters.sync([{"path": identity}], None, Mock())
        assert not errors

    async def read_file(path: str) -> AsyncIterator[bytes]:
        yield (committed / path).read_bytes()

    def sglang(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        served.append(json.loads(request.content)["lora_path"])
        return httpx.Response(
            200, json={"meta_info": {"output_token_logprobs": [[-0.1, 5]]}}
        )

    served: list[str] = []
    replica = create_app(staged, transport=httpx.MockTransport(sglang))
    pool = modal_app.SamplerPool(
        asyncio.run(modal_app.module_for(LORA_DEFINITION)),
        "http://replica",
        False,
        AsyncMock(),
        on_missing_adapter=lambda identity: modal_app._stage_adapter(spec, identity),
    )
    volume = Mock(spec=modal.Volume)
    volume.read_file.aio = read_file
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "sampler_storage", ModalSamplerStorage(volume))
    monkeypatch.setattr(modal_app, "publish_snapshot_async", stage)
    monkeypatch.setattr(modal_app, "_sampler_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(modal_app, "proxy_auth_headers", dict)
    task = {
        **base_task(LORA_DEFINITION),
        "model_id": "model-a",
        "publish_version": 1,
        "latest": True,
        "session_id": "s",
        "base_model": "base",
    }

    async def sample(request_id: str, exact: int | None = None) -> None:
        request = {**task, "request_id": request_id}
        if exact is not None:
            request.update(latest=False, publish_version=exact)
        if api == "sample":
            prompt = {"chunks": [{"type": "encoded_text", "tokens": [1]}]}
            await modal_app.execute_sample.local(
                {**request, "payload": {"prompt": prompt}}
            )
        else:
            body = {"model": "m", "prompt": [1], "max_tokens": 1}
            payload = {"route": "completions", "body": body}
            async for _ in modal_app.execute_openai.local(
                {**request, "payload": payload}
            ):
                pass

    async def run() -> None:
        async with (
            replica.router.lifespan_context(replica),
            httpx.AsyncClient(transport=httpx.ASGITransport(replica)) as client,
        ):
            monkeypatch.setattr(modal_app, "_pool_http_client", lambda: client)
            await stage({}, commit(1))
            await sample("before")
            commit(2)  # The trainer saved it, but its call to the pool failed.
            await sample("after")
            (committed / "model-a/latest").write_text("model-b/weight_v000001")
            with pytest.raises(ValueError, match="unexpected snapshot for model-a"):
                await sample("invalid")
            await sample("named", exact=2)
            await sample("previous", exact=1)

    asyncio.run(run())
    assert served == [VersionRef("model-a", v).identity for v in (1, 2, 2, 1)]


def test_checkpoint_metadata_reader_reloads_existing_volume(
    tmp_path,
    monkeypatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    target = tmp_path / "volume"
    root = tmp_path / "checkpoints"
    checkpoint = target / "model" / "weights" / "checkpoint"
    checkpoint.mkdir(parents=True)
    root.symlink_to(target, target_is_directory=True)
    metadata = {
        "schema_version": 1,
        "base_model": "Qwen/Qwen3-4B",
        "engine_definition_id": "qwen3_4b_lora32_16k",
        "parameterization": {"type": "lora"},
        "lora_config": {"rank": 32},
    }
    (checkpoint / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    reloads = []

    class Volume:
        def reload(self) -> None:
            reloads.append(True)

    monkeypatch.setattr(modal_app, "CHECKPOINT_ROOT", str(root))
    monkeypatch.setattr(modal_app, "checkpoint_volume", Volume())

    checkpoint_uri = root / "model" / "weights" / "checkpoint"
    assert (
        asyncio.run(modal_app._read_checkpoint_metadata(str(checkpoint_uri)))
        == metadata
    )
    assert reloads == [True]


def test_sample_touch_refreshes_pinned_pool_at_most_once_per_interval(
    monkeypatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = FFTPoolSpec("definition", "model", False, 3)
    clock = [1000.0]
    puts = []

    class Registry:
        async def put(self, key, value):
            puts.append((key, value["touched_at"]))

    monkeypatch.setattr(modal_app, "_pool_touches", {})
    monkeypatch.setattr(modal_app, "fft_pool_kv", Registry)
    monkeypatch.setattr(modal_app, "time", SimpleNamespace(time=lambda: clock[0]))

    async def run() -> None:
        await modal_app._touch_fft_pool(spec)
        await modal_app._touch_fft_pool(spec)
        clock[0] += modal_app.FFT_POOL_TOUCH_INTERVAL
        await modal_app._touch_fft_pool(spec)
        await modal_app._touch_fft_pool(FFTPoolSpec("definition", "model", True, 0))

    asyncio.run(run())

    key = f"fft_pool_touch:{spec.app_name}"
    assert puts == [(key, 1000.0), (key, 1060.0)]


def test_cleanup_redeploys_pool_touched_while_stopping(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = FFTPoolSpec("definition", "model", False, 3)
    key = f"fft_pool:{spec.app_name}"
    registry = InMemoryKeyValueStore()
    events = []

    class Pool:
        def __init__(self, *args):
            pass

        async def discover_replicas_async(self):
            return []

    def stop(stopping):
        events.append(f"stop:{stopping.app_name}")
        asyncio.run(modal_app._touch_fft_pool(stopping))

    async def spawn(record):
        events.append(f"deploy:{FFTPoolSpec(**record).app_name}")

    monkeypatch.setattr(modal_app, "_pool_touches", {})
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: registry)
    monkeypatch.setattr(
        modal_app, "shared_kv", lambda: RoutedTestStore(InMemoryKeyValueStore())
    )
    monkeypatch.setattr(modal_app, "ModalFlashPool", Pool)
    monkeypatch.setattr(modal_app, "stop_pool", stop)
    monkeypatch.setattr(
        modal_app, "ensure_fft_pool", SimpleNamespace(spawn=SimpleNamespace(aio=spawn))
    )

    async def run() -> tuple[str, ...]:
        await registry.put(key, {**spec.as_dict(), "touched_at": 0.0})
        await registry.put(f"fft_pool_touch:{spec.app_name}", {"touched_at": 1.0})
        return await modal_app._cleanup_fft_pools()

    assert asyncio.run(run()) == (spec.app_name,)
    assert asyncio.run(registry.get(key)) is None
    assert events == [f"stop:{spec.app_name}", f"deploy:{spec.app_name}"]


def test_cleanup_stops_superseded_lora_pool(lora_apps: LoraPoolApps) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = lora_apps.registry
    current = LoraPoolSpec(LORA_DEFINITION)
    superseded = LoraPoolSpec(LORA_DEFINITION, stitch=False)
    in_use = LoraPoolSpec("other-lora")
    lora_apps.running.update(spec.app_name for spec in (superseded, in_use))

    model = ModelRecord(
        model_id="model-a",
        session_id="session",
        model_seq_id=0,
        engine_definition_id=LORA_DEFINITION,
        spec={},
        created_at=1.0,
    )

    async def run() -> tuple[str, ...]:
        await registry.put(model_key(model.model_id), model.model_dump(mode="json"))
        await registry.put(f"lora_pool:{current.app_name}", current.as_dict())
        await registry.put(f"lora_pool:{superseded.app_name}", superseded.as_dict())
        await registry.put(f"lora_pool:{in_use.app_name}", in_use.as_dict())
        await registry.put(
            f"lora_pool_touch:{in_use.app_name}", {"touched_at": time.time()}
        )
        idle = await modal_app._cleanup_lora_pools()
        await asyncio.gather(*modal_app.ensure_lora_pool.calls)
        return idle

    assert asyncio.run(run()) == (superseded.app_name,)
    assert lora_apps.events == [f"stop:{superseded.app_name}"]
    assert asyncio.run(registry.get(f"lora_pool:{current.app_name}")) is not None
    assert asyncio.run(registry.get(f"lora_pool:{in_use.app_name}")) is not None
    assert asyncio.run(registry.get(f"lora_pool:{superseded.app_name}")) is None


def test_stale_adapters_leave_running_stitch_pools(monkeypatch, caplog) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    pools = [LoraPoolSpec("broken-lora"), LoraPoolSpec(LORA_DEFINITION)]
    legacy = LoraPoolSpec(LORA_DEFINITION, stitch=False)
    registry = recorded_pools(legacy)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    withdrawn = []

    async def withdraw(pool: LoraPoolSpec, run: dict, live: set[str]) -> None:
        if pool.definition_id == "broken-lora":
            raise RuntimeError("control unreachable")
        withdrawn.append((pool, run["start_id"], live))

    monkeypatch.setattr(modal_app, "withdraw_stale", withdraw)
    model = ModelRecord(
        model_id="model-a",
        session_id="session",
        model_seq_id=0,
        engine_definition_id=LORA_DEFINITION,
        spec={},
        created_at=1.0,
    )

    async def run() -> None:
        await registry.put(model_key(model.model_id), model.model_dump(mode="json"))
        for pool in pools:
            await registry.put(
                f"lora_pool:{pool.app_name}", {**pool.as_dict(), "start_id": "start-1"}
            )
        await modal_app._withdraw_stale_adapters()

    asyncio.run(run())
    assert withdrawn == [(pools[1], "start-1", {"model-a"})]
    assert "control unreachable" in caplog.text


def test_cleaner_loses_models_on_removed_definitions(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    kv = InMemoryKeyValueStore()
    registry = InMemoryKeyValueStore()
    recipe = load(config_path("qwen35-9b-fft-64k"))
    recipe.name = "added-after-startup"
    added = DeploymentConfig.create(recipe)
    register_recipes(
        modal_app,
        modal_app.deployment_kv(),
        *[
            DeploymentConfig.create(load(config_path(name)))
            for name in ("qwen35-9b-lora-16k", "qwen35-4b-fft-64k")
        ],
        added,
    )
    stopped = []
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(kv))
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: registry)
    monkeypatch.setattr(
        modal_app, "stop_pool", lambda spec: stopped.append(spec.app_name)
    )
    pools = {}

    async def seed(definition_id: str, model_id: str) -> None:
        record = ModelRecord(
            model_id=model_id,
            session_id="session",
            model_seq_id=0,
            engine_definition_id=definition_id,
            spec={},
            created_at=1.0,
        )
        await kv.put(model_key(model_id), record.model_dump(mode="json"))
        await kv.put(placement_key(model_id), {"placed": True})
        await kv.put(trainer_demand_key(model_id), {"demand": True})
        pool = FFTPoolSpec(definition_id, model_id, True, 0)
        pools[model_id] = pool
        await registry.put(f"fft_pool:{pool.app_name}", pool.as_dict())

    async def run() -> None:
        await seed(FULL_DEFINITION, "live")
        await seed(added.definition_id, "added")
        await seed("removed_definition", "orphan")
        assert await modal_app._lose_undefined_models() == ("orphan",)
        assert await modal_app._cleanup_fft_pools() == (pools["orphan"].app_name,)
        for model_id in ("live", "added"):
            assert await kv.get(placement_key(model_id)) is not None
            assert await kv.get(trainer_demand_key(model_id)) is not None
        assert await kv.get(placement_key("orphan")) is None
        assert await kv.get(trainer_demand_key("orphan")) is None

    asyncio.run(run())
    assert stopped == [pools["orphan"].app_name]
    assert asyncio.run(modal_app.parameterization_for("removed_definition")) is None


def test_checkpoint_volume_listing_and_delete(tmp_path, monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    events: list[str] = []

    class Volume:
        def __init__(self, name: str) -> None:
            self.name = name

        def reload(self) -> None:
            events.append(f"reload:{self.name}")

        def commit(self) -> None:
            events.append(f"commit:{self.name}")

    checkpoints = tmp_path / "checkpoints"
    monkeypatch.setattr(modal_app, "CHECKPOINT_ROOT", str(checkpoints))
    monkeypatch.setattr(modal_app, "checkpoint_volume", Volume("ckpt"))

    lora = checkpoints / "step-1" / "model-a"
    lora.mkdir(parents=True)
    (lora / "checkpoint_rank0.pt").write_bytes(b"a" * 10)
    (lora / "metadata.json").write_text(json.dumps({"base_model": "Qwen/Qwen3-4B"}))
    fft = checkpoints / "latest" / "model-b"
    fft.mkdir(parents=True)
    (fft / "metadata.json").write_text("{}")
    (fft / "checkpoint_rank0.pt").write_bytes(b"b" * 7)
    (fft / "nested").mkdir()
    (fft / "nested" / "shard").write_bytes(b"c" * 3)
    (checkpoints / "step-1" / "stray.txt").write_text("x")
    (checkpoints / "step-1" / "incomplete").mkdir()

    entries = asyncio.run(modal_app._list_checkpoints(None))
    assert sorted(
        (entry["model_id"], entry["name"], entry["size_bytes"], entry["metadata"])
        for entry in entries
    ) == [
        (
            "model-a",
            "step-1",
            10 + (lora / "metadata.json").stat().st_size,
            {"base_model": "Qwen/Qwen3-4B"},
        ),
        ("model-b", "latest", 12, {}),
    ]
    assert {entry["path"] for entry in entries} == {str(lora), str(fft)}
    assert [
        entry["name"] for entry in asyncio.run(modal_app._list_checkpoints("model-b"))
    ] == ["latest"]
    assert asyncio.run(modal_app._list_checkpoints("model-c")) == []
    assert events == ["reload:ckpt"] * 3

    events.clear()
    asyncio.run(modal_app._delete_checkpoint(str(lora)))
    assert not lora.exists()
    assert events == ["reload:ckpt", "commit:ckpt"]
    with pytest.raises(RecordNotFound):
        asyncio.run(modal_app._delete_checkpoint(str(lora)))
    with pytest.raises(ValueError):
        asyncio.run(modal_app._delete_checkpoint(str(tmp_path / "elsewhere")))


def test_pool_cleanup_continues_after_failure_and_retries_entry(monkeypatch, caplog):
    modal_app = importlib.import_module("spindle.providers.modal.app")

    class FailureFirstRegistry(InMemoryKeyValueStore):
        async def list_items(self, *prefixes):
            items = await super().list_items(*prefixes)
            return tuple(
                sorted(items, key=lambda item: item[1]["model_id"] != "failed")
            )

    registry = FailureFirstRegistry()
    pools = [
        FFTPoolSpec("definition", model, True, 0) for model in ("failed", "healthy")
    ]
    calls = []
    fail = True

    def stop(spec):
        calls.append(spec.model_id)
        if spec.model_id == "failed" and fail:
            raise RuntimeError("stop unavailable")

    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: registry)
    monkeypatch.setattr(
        modal_app, "shared_kv", lambda: RoutedTestStore(InMemoryKeyValueStore())
    )
    monkeypatch.setattr(modal_app, "stop_pool", stop)

    async def run():
        nonlocal fail
        for spec in pools:
            await registry.put(f"fft_pool:{spec.app_name}", spec.as_dict())
        assert await modal_app._cleanup_fft_pools() == (pools[1].app_name,)
        assert await registry.get(f"fft_pool:{pools[0].app_name}") is not None
        assert await registry.get(f"fft_pool:{pools[1].app_name}") is None
        fail = False
        assert await modal_app._cleanup_fft_pools() == (pools[0].app_name,)
        assert not await registry.list_items("fft_pool:")

    asyncio.run(run())
    assert calls == ["failed", "healthy", "failed"]
    assert "stop unavailable" in caplog.text


def test_cleanup_removes_already_stopped_pool_from_registry(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spec = FFTPoolSpec("definition", "stopped", True, 0)
    key = f"fft_pool:{spec.app_name}"
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: registry)
    monkeypatch.setattr(
        modal_app, "shared_kv", lambda: RoutedTestStore(InMemoryKeyValueStore())
    )
    monkeypatch.setattr(fft_pool.shutil, "which", lambda _: "/bin/modal")
    monkeypatch.setattr(
        fft_pool.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 1, "", "App is already stopped. (Stopped yesterday).\n"
        ),
    )

    async def run():
        await registry.put(key, spec.as_dict())
        assert await modal_app._cleanup_fft_pools() == (spec.app_name,)
        assert await registry.get(key) is None
        assert await modal_app._cleanup_fft_pools() == ()

    asyncio.run(run())


@pytest.mark.parametrize("missing", [False, True])
def test_concurrent_lora_pool_checks_only_resolve_once(monkeypatch, missing):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spec = LoraPoolSpec(LORA_DEFINITION)
    lookups, deployments = [], []

    async def lookup(pool):
        lookups.append(pool)
        await asyncio.sleep(0)
        if missing:
            raise modal_app.modal.exception.NotFoundError("pool missing")
        return "https://gateway"

    async def deploy(record):
        deployments.append(record)
        await asyncio.sleep(0)
        await registry.put(
            f"lora_pool:{spec.app_name}", {**record, "touched_at": 1000.0}
        )
        return "https://gateway"

    monkeypatch.setattr(modal_app, "lora_pool_gateway", lookup)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=deploy)),
    )

    async def run():
        if not missing:
            await registry.put(f"lora_pool:{spec.app_name}", spec.as_dict())
        values = await asyncio.gather(
            *(modal_app._ready_lora_pool(spec) for _ in range(96))
        )
        assert values == ["https://gateway"] * 96
        assert await modal_app._ready_lora_pool(spec) == "https://gateway"
        assert await registry.get(f"lora_pool:{spec.app_name}") is not None

    asyncio.run(run())
    assert lookups == [spec]
    assert deployments == ([spec.as_dict()] if missing else [])


def test_lora_readiness_refreshes_touch_and_recovers_missing_pool(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = LoraPoolSpec(LORA_DEFINITION)
    registry = recorded_pools(spec)
    touch = f"lora_pool_touch:{spec.app_name}"
    clock = [1000.0]
    exists = [True]
    lookups, deployments = [], []

    async def lookup(pool):
        lookups.append(clock[0])
        if not exists[0]:
            raise modal_app.modal.exception.NotFoundError("stopped")
        return "https://gateway"

    async def deploy(record):
        deployments.append(record)
        exists[0] = True
        return "https://gateway"

    monkeypatch.setattr(
        modal_app,
        "time",
        SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]),
    )
    monkeypatch.setattr(modal_app, "lora_pool_gateway", lookup)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=deploy)),
    )

    async def run():
        await modal_app._ready_lora_pool(spec)
        clock[0] += 59
        await modal_app._ready_lora_pool(spec)
        assert await registry.get(touch) == {"touched_at": 1000}
        clock[0] += 1
        await modal_app._ready_lora_pool(spec)
        assert await registry.get(touch) == {"touched_at": 1060}
        exists[0] = False
        clock[0] += 60
        await modal_app._ready_lora_pool(spec)
        # The pool runs, but nothing could publish to it.
        await registry.delete(f"lora_pool:{spec.app_name}")
        clock[0] += 60
        await modal_app._ready_lora_pool(spec)

    asyncio.run(run())
    assert lookups == [1000, 1060, 1120, 1180]
    assert deployments == [spec.as_dict()] * 2


def test_lora_readiness_does_not_cache_errors_or_deploy_on_network_failure(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    spec = LoraPoolSpec(LORA_DEFINITION)
    attempts = []

    async def lookup(pool):
        attempts.append(pool)
        if len(attempts) == 1:
            raise RuntimeError("lookup transport failed")
        return "https://gateway"

    async def deploy(record):
        pytest.fail("Only NotFound should deploy a pool")

    monkeypatch.setattr(modal_app, "lora_pool_gateway", lookup)
    registry = recorded_pools(spec)
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=deploy)),
    )

    async def run():
        with pytest.raises(RuntimeError, match="lookup transport"):
            await modal_app._ready_lora_pool(spec)
        assert await modal_app._ready_lora_pool(spec) == "https://gateway"

    asyncio.run(run())
    assert len(attempts) == 2


def test_sampling_session_readiness_reuses_cached_pool(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    lookups = []

    async def lookup(spec):
        lookups.append(spec)
        return "https://gateway"

    async def deploy(record):
        pytest.fail("Warm session creation should not use serialized deployment")

    monkeypatch.setattr(modal_app, "lora_pool_gateway", lookup)
    registry = recorded_pools(LoraPoolSpec(LORA_DEFINITION))
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "fft_pool_kv", InMemoryKeyValueStore)
    monkeypatch.setattr(modal_app, "ModalSessionKeyValueStores", SimpleNamespace)
    monkeypatch.setattr(
        modal_app,
        "ensure_lora_pool",
        SimpleNamespace(remote=SimpleNamespace(aio=deploy)),
    )
    session = SimpleNamespace(
        engine_definition_id=LORA_DEFINITION, model_id="existing-model"
    )

    async def run():
        plane = modal_app._plane()
        await asyncio.gather(*(plane.ensure_sampling_pool(session) for _ in range(6)))
        await modal_app._ready_lora_pool(LoraPoolSpec(LORA_DEFINITION))

    asyncio.run(run())
    assert lookups == [LoraPoolSpec(LORA_DEFINITION)]


def test_lora_readiness_cache_is_per_definition(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    lookups = []

    async def lookup(spec):
        lookups.append(spec)
        return f"https://{spec.app_name}"

    monkeypatch.setattr(modal_app, "lora_pool_gateway", lookup)
    registry = recorded_pools(LoraPoolSpec(LORA_DEFINITION), LoraPoolSpec("other-lora"))
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))

    async def run():
        first = LoraPoolSpec(LORA_DEFINITION)
        second = LoraPoolSpec("other-lora")
        assert await modal_app._ready_lora_pool(
            first
        ) != await modal_app._ready_lora_pool(second)
        await modal_app._ready_lora_pool(first)

    asyncio.run(run())
    assert [spec.definition_id for spec in lookups] == [LORA_DEFINITION, "other-lora"]


def test_lora_cleanup_continues_after_failure_and_retries(
    lora_apps: LoraPoolApps,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = lora_apps.registry
    failed, healthy = LoraPoolSpec("failed-lora"), LoraPoolSpec("healthy-lora")
    lora_apps.running = {failed.app_name, healthy.app_name}

    def fail(spec: LoraPoolSpec) -> None:
        if spec == failed:
            raise RuntimeError("stop unavailable")

    async def clean() -> list[str | BaseException | None]:
        modal_app.ensure_lora_pool.calls.clear()
        await modal_app._cleanup_lora_pools()
        return await asyncio.gather(
            *modal_app.ensure_lora_pool.calls, return_exceptions=True
        )

    async def run() -> None:
        for spec in (failed, healthy):
            await registry.put(f"lora_pool:{spec.app_name}", spec.as_dict())
        lora_apps.on_stop = fail
        [error, _] = await clean()
        assert str(error) == "stop unavailable"
        assert [key for key, _ in await registry.list_items("lora_pool:")] == [
            f"lora_pool:{failed.app_name}"
        ]
        lora_apps.on_stop = lambda spec: None
        await clean()
        assert not await registry.list_items("lora_pool:")

    asyncio.run(run())
    assert lora_apps.events == [f"stop:{healthy.app_name}", f"stop:{failed.app_name}"]


def test_a_sample_during_an_idle_stop_gets_a_new_pool(lora_apps: LoraPoolApps) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = lora_apps.registry
    spec = LoraPoolSpec(LORA_DEFINITION)
    record_key = f"lora_pool:{spec.app_name}"

    async def run() -> None:
        loop = asyncio.get_running_loop()
        samples = []

        def sample_arrives(stopping: LoraPoolSpec) -> None:
            async def start() -> None:
                samples.append(asyncio.create_task(modal_app._ready_lora_pool(spec)))
                while await registry.get(f"lora_pool_touch:{spec.app_name}") is None:
                    await asyncio.sleep(0)

            asyncio.run_coroutine_threadsafe(start(), loop).result(timeout=5)

        lora_apps.on_stop = sample_arrives
        await registry.put(record_key, {**spec.as_dict(), "start_id": "old"})
        await modal_app._cleanup_lora_pools()
        await asyncio.gather(*modal_app.ensure_lora_pool.calls)
        assert await samples[0] == f"https://{spec.app_name}"
        assert (await registry.get(record_key))["start_id"] == "new"

    asyncio.run(run())
    assert lora_apps.events == [f"stop:{spec.app_name}", f"deploy:{spec.app_name}"]


@pytest.mark.parametrize(
    "change", ["replaced", "touched", "touched at the last moment"]
)
def test_an_idle_stop_leaves_a_pool_that_came_back_into_use(
    lora_apps: LoraPoolApps, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = lora_apps.registry
    spec = LoraPoolSpec(LORA_DEFINITION)
    idle = {**spec.as_dict(), "start_id": "old"}
    expected = {**idle, "start_id": "new"} if change == "replaced" else idle
    record_key = f"lora_pool:{spec.app_name}"

    async def touch() -> None:
        await registry.put(
            f"lora_pool_touch:{spec.app_name}", {"touched_at": time.time()}
        )

    async def delete(key: str) -> None:
        await InMemoryKeyValueStore.delete(registry, key)
        await touch()

    async def run() -> None:
        await registry.put(record_key, expected)
        if change == "touched":
            await touch()
        elif change == "touched at the last moment":
            monkeypatch.setattr(registry, "delete", delete)
        await modal_app.ensure_lora_pool.run(spec.as_dict(), idle)
        assert await registry.get(record_key) == expected

    asyncio.run(run())
    assert lora_apps.events == []


def test_startup_failure_expires_so_transient_errors_do_not_disable_training(
    monkeypatch,
):
    app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    monkeypatch.setattr(app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(app.time, "time", lambda: 1000.0)

    async def check():
        key = f"deployment_failure:{LORA_DEFINITION}"
        await registry.put(
            key,
            {
                "error": "temporary host failure",
                "instance_id": "engine-a",
                "failed_at": 999.0,
            },
        )
        assert "automatic retries" in await app.deployment_error(LORA_DEFINITION)
        monkeypatch.setattr(app.time, "time", lambda: 1300.0)
        assert await app.deployment_error(LORA_DEFINITION) is None
        assert await registry.get(key) is None

    asyncio.run(check())


def test_trainer_gpu_wait_reports_the_recipes_gpus(monkeypatch) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")

    async def stats():
        return SimpleNamespace(backlog=1, num_total_runners=0)

    looked_up = []

    def from_name(app_name, name, **kwargs):
        looked_up.append((app_name, name))
        return SimpleNamespace(get_current_stats=SimpleNamespace(aio=stats))

    monkeypatch.setattr(modal.Function, "from_name", from_name)
    wait = gpu_wait(modal_app._trainer_function, modal_app._trainer_gpus)
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    label = asyncio.run(wait(LORA_DEFINITION))
    assert looked_up == [(recipe.trainer_app_name, "trainer")]
    assert label == gpu_label(
        recipe.recipe.trainer_gpu,
        recipe.recipe.trainer_gpus_per_node,
        recipe.recipe.trainer_nodes,
    )


def app_deploy_fakes(monkeypatch, deployed):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    store = InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(store))
    monkeypatch.setattr(modal_app, "fft_pool_kv", lambda: store)

    async def exists(name):
        return name in deployed

    monkeypatch.setattr(modal_app, "_app_exists", exists)
    monkeypatch.setattr(modal_app, "stop_lora_pool", lambda pool: None)
    return modal_app, store


def test_apps_status_reports_ready_missing_deploying_and_failed(monkeypatch):
    deployed = set()
    modal_app, store = app_deploy_fakes(monkeypatch, deployed)
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    key = modal_app._app_deploy_key(recipe.name)
    running = AsyncMock(return_value=True)
    monkeypatch.setattr(modal_app, "_call_running", running)

    def status():
        return asyncio.run(modal_app._apps_status(recipe))

    assert status() == {"apps": "missing"}
    asyncio.run(store.put(key, {"call_id": "fc-1"}))
    assert status() == {"apps": "deploying"}
    running.side_effect = RuntimeError("container died")
    assert status() == {"apps": "failed", "apps_error": "container died"}
    asyncio.run(store.put(key, {"call_id": "fc-1", "error": "trainer deploy failed"}))
    assert status() == {"apps": "failed", "apps_error": "trainer deploy failed"}
    asyncio.run(store.put(key, {"claimed_at": time.time()}))
    assert status() == {"apps": "deploying"}
    asyncio.run(store.put(key, {"claimed_at": time.time() - 3600}))
    assert status() == {"apps": "missing"}
    deployed |= {recipe.trainer_app_name, recipe.inference_app_name}
    assert status() == {"apps": "ready"}


def test_app_deploy_starts_once_and_retries_after_a_failure(monkeypatch):
    modal_app, store = app_deploy_fakes(monkeypatch, set())
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    calls = iter(SimpleNamespace(object_id=f"fc-{i}") for i in range(3))
    spawn = AsyncMock(side_effect=lambda name: next(calls))
    monkeypatch.setattr(modal_app.deploy_apps, "spawn", SimpleNamespace(aio=spawn))
    monkeypatch.setattr(modal_app, "_call_running", AsyncMock(return_value=True))
    asyncio.run(modal_app._start_app_deploy(recipe))
    asyncio.run(modal_app._start_app_deploy(recipe))
    assert spawn.await_count == 1
    key = modal_app._app_deploy_key(recipe.name)
    asyncio.run(store.put(key, {"call_id": "fc-0", "error": "boom"}))
    asyncio.run(modal_app._start_app_deploy(recipe))
    assert spawn.await_count == 2
    assert asyncio.run(store.get(key)) == {"call_id": "fc-1"}


def test_deploy_apps_builds_only_missing_apps_then_starts_weights(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    modal_app, store = app_deploy_fakes(monkeypatch, {recipe.trainer_app_name})
    key = modal_app._app_deploy_key(recipe.name)
    asyncio.run(store.put(key, {"call_id": "fc-1"}))
    built = []
    monkeypatch.setattr(
        modal_app, "_deploy_app", lambda deployment, role: built.append(role)
    )
    weights = AsyncMock()
    monkeypatch.setattr(modal_app, "_start_weights_download", weights)
    asyncio.run(modal_app.deploy_apps.local(recipe.name))
    assert built == ["inference"]
    assert asyncio.run(store.get(key)) is None
    weights.assert_awaited_once_with(recipe.name)


def test_deploy_apps_records_the_error_when_a_deploy_fails(monkeypatch):
    modal_app, store = app_deploy_fakes(monkeypatch, set())
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))

    def fail(deployment, role):
        raise RuntimeError(f"{role} deploy failed: no quota")

    monkeypatch.setattr(modal_app, "_deploy_app", fail)
    monkeypatch.setattr(modal_app.modal, "current_function_call_id", lambda: "fc-9")
    with pytest.raises(RuntimeError, match="no quota"):
        asyncio.run(modal_app.deploy_apps.local(recipe.name))
    assert asyncio.run(store.get(modal_app._app_deploy_key(recipe.name))) == {
        "call_id": "fc-9",
        "error": "trainer deploy failed: no quota",
    }


def test_stop_apps_stops_only_deployed_apps_and_forgets_the_deploy(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    modal_app, store = app_deploy_fakes(monkeypatch, {recipe.trainer_app_name})
    key = modal_app._app_deploy_key(recipe.name)
    asyncio.run(store.put(key, {"call_id": "fc-1", "error": "boom"}))
    stopped = []
    monkeypatch.setattr(modal_app, "_stop_app", stopped.append)
    asyncio.run(modal_app._stop_apps(recipe))
    assert stopped == [recipe.trainer_app_name]
    assert asyncio.run(store.get(key)) is None


def test_stop_apps_stops_and_forgets_the_configs_sampler_pools(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    lora = LoraPoolSpec(recipe.definition_id, modal_app.APP_NAME)
    legacy = LoraPoolSpec(recipe.definition_id, modal_app.APP_NAME, stitch=False)
    fft = FFTPoolSpec.base(recipe.definition_id, modal_app.APP_NAME)
    other = FFTPoolSpec.base("other-config", modal_app.APP_NAME)
    modal_app, store = app_deploy_fakes(monkeypatch, {legacy.app_name})
    stopped = []
    monkeypatch.setattr(modal_app, "_stop_app", stopped.append)
    monkeypatch.setattr(
        modal_app, "stop_lora_pool", lambda pool: stopped.append(pool.app_name)
    )

    async def run():
        for pool in (lora, legacy):
            await store.put(f"lora_pool:{pool.app_name}", pool.as_dict())
            await store.put(f"lora_pool_touch:{pool.app_name}", {"touched_at": 1.0})
        for spec in (fft, other):
            await store.put(f"fft_pool:{spec.app_name}", spec.as_dict())
            await store.put(f"fft_pool_touch:{spec.app_name}", {"touched_at": 1.0})
        await modal_app._stop_apps(recipe)
        return {key for key, _ in await store.list_items("")}

    remaining = asyncio.run(run())
    assert sorted(stopped) == sorted([lora.app_name, legacy.app_name, fft.app_name])
    assert remaining == {
        f"fft_pool:{other.app_name}",
        f"fft_pool_touch:{other.app_name}",
    }


def test_a_failing_app_lookup_reports_unknown_and_starts_no_deploy(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    store = InMemoryKeyValueStore()
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(store))
    lookup = AsyncMock(side_effect=RuntimeError("rate limited"))
    monkeypatch.setattr(modal.App, "lookup", SimpleNamespace(aio=lookup))
    spawn = AsyncMock()
    monkeypatch.setattr(modal_app.deploy_apps, "spawn", SimpleNamespace(aio=spawn))
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    assert asyncio.run(modal_app._app_exists(recipe.trainer_app_name)) is None
    assert asyncio.run(modal_app._apps_status(recipe)) == {"apps": "unknown"}
    asyncio.run(modal_app._start_app_deploy(recipe))
    spawn.assert_not_awaited()
    with pytest.raises(RuntimeError, match="could not look up"):
        asyncio.run(modal_app.deploy_apps.local(recipe.name))


def test_app_deploy_records_route_to_a_known_shared_store():
    from spindle.providers.modal.kv import KEY_STORES, RoutedKeyValueStore

    modal_app = importlib.import_module("spindle.providers.modal.app")
    key = modal_app._app_deploy_key("variant")
    stores = {domain: object() for domain in set(KEY_STORES.values())}
    assert RoutedKeyValueStore(stores)._store(key) is stores["engines"]


@pytest.mark.parametrize(
    "step", ["lookup", "claim", "spawn", "record_call", "worker_died"]
)
def test_a_crash_at_any_step_of_a_deploy_leaves_a_status_a_repost_recovers_from(
    monkeypatch, step
):
    """No step of starting or running a deploy can strand it as "deploying"."""
    modal_app, store = app_deploy_fakes(monkeypatch, set())
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    now = [1_000.0]
    monkeypatch.setattr(modal_app.time, "time", lambda: now[0])
    calls = iter(SimpleNamespace(object_id=f"fc-{i}") for i in range(5))
    spawn = AsyncMock(side_effect=lambda name: next(calls))
    monkeypatch.setattr(modal_app.deploy_apps, "spawn", SimpleNamespace(aio=spawn))
    # Every spawned worker has died without recording an outcome.
    monkeypatch.setattr(modal_app, "_call_running", AsyncMock(return_value=False))

    with monkeypatch.context() as failing:
        if step == "lookup":

            async def unknown(name):
                return None

            failing.setattr(modal_app, "_app_exists", unknown)
        elif step == "claim":
            failing.setattr(
                store, "put_if_absent", AsyncMock(side_effect=RuntimeError("down"))
            )
        elif step == "spawn":
            failing.setattr(
                modal_app.deploy_apps,
                "spawn",
                SimpleNamespace(aio=AsyncMock(side_effect=RuntimeError("down"))),
            )
        elif step == "record_call":
            put = store.put

            async def put_fails_for_the_call_id(key, value):
                if "call_id" in value:
                    raise RuntimeError("down")
                await put(key, value)

            failing.setattr(store, "put", put_fails_for_the_call_id)
        with contextlib.suppress(RuntimeError):
            asyncio.run(modal_app._start_app_deploy(recipe))

    now[0] += modal_app.APP_DEPLOY_CLAIM_S + 1
    status = asyncio.run(modal_app._apps_status(recipe))["apps"]
    assert status in {"missing", "failed"}, status
    spawned = spawn.await_count
    asyncio.run(modal_app._start_app_deploy(recipe))  # what a re-sent POST does
    assert spawn.await_count == spawned + 1


def test_deploy_apps_stops_what_it_deployed_for_a_config_removed_meanwhile(monkeypatch):
    modal_app = importlib.import_module("spindle.providers.modal.app")
    recipe = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    deployed = set()
    modal_app, _ = app_deploy_fakes(monkeypatch, deployed)
    lookups = iter([recipe, None])

    async def get(name):
        return next(lookups)

    monkeypatch.setattr(modal_app.DEPLOYMENTS, "get", get)
    monkeypatch.setattr(
        modal_app,
        "_deploy_app",
        lambda deployment, role: deployed.add(deployment.trainer_app_name),
    )
    stopped = []
    monkeypatch.setattr(modal_app, "_stop_app", stopped.append)
    monkeypatch.setattr(modal_app, "_start_weights_download", AsyncMock())
    asyncio.run(modal_app.deploy_apps.local(recipe.name))
    assert stopped == [recipe.trainer_app_name]
    modal_app._start_weights_download.assert_not_awaited()


@pytest.fixture
def route_task(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict]:
    app = importlib.import_module("spindle.providers.modal.app")
    definition = asyncio.run(app.module_for(LORA_DEFINITION))
    pool = app.SamplerPool(definition, "https://gateway", False, AsyncMock())

    async def read_file(path: str) -> AsyncIterator[bytes]:
        assert path == definition.asset_path.removeprefix("/assets/") + "/config.json"
        yield b'{"text_config": {"num_hidden_layers": 2, "num_experts_per_tok": 1}}'

    def handle(request: httpx.Request) -> httpx.Response:
        assert "_spindle_capture" not in json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "output_token_logprobs": [[-0.1, 5]],
                    "routed_experts": "AQI=",
                    "routed_experts_dtype": "uint8",
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(app, "_pool_http_client", lambda: client)
    monkeypatch.setattr(app, "_sampler_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(
        app, "model_assets", SimpleNamespace(read_file=SimpleNamespace(aio=read_file))
    )
    monkeypatch.setattr(app, "proxy_auth_headers", dict)
    yield {
        **base_task(LORA_DEFINITION),
        "request_id": "r",
        "session_id": "s",
        "capture_plan": {"routed_experts": True},
        "payload": {"prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]}},
    }
    asyncio.run(client.aclose())


def test_only_registered_rollout_saves_routes_using_model_config(
    monkeypatch: pytest.MonkeyPatch, route_task: dict
) -> None:
    app = importlib.import_module("spindle.providers.modal.app")
    tasks = InMemorySessionKeyValueStores()
    store = InMemoryCaptureStore()
    monkeypatch.setattr(app, "ModalSessionKeyValueStores", lambda: tasks)
    monkeypatch.setattr(app, "_capture_store", lambda: store)

    async def run() -> None:
        monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-duplicate")
        duplicate = asyncio.create_task(app.execute_sample.local(route_task))
        await asyncio.sleep(0)
        await tasks.for_session("s").put_if_absent(call_key("r"), "fc-owner")
        assert (await duplicate)["type"] == "sample_rejected"
        assert await store.read_sequence("s", "r:0") is None
        monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-owner")
        assert (await app.execute_sample.local(route_task))["type"] == "sample"
        capture = await store.read_sequence("s", "r:0")
        assert capture is not None and capture.routed_experts is not None
        assert capture.routed_experts.tolist() == [[[1], [2]]]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("write_sequence", TimeoutError()),
        ("write_sequence", OSError()),
        ("_check_capture_owner", TimeoutError()),
        ("_capture_dimensions", OSError()),
    ],
)
def test_capture_failure_is_terminal_after_modal_retries(
    monkeypatch: pytest.MonkeyPatch, route_task: dict, stage: str, error: Exception
) -> None:
    app = importlib.import_module("spindle.providers.modal.app")
    store = InMemoryCaptureStore()
    monkeypatch.setattr(app, "_capture_store", lambda: store)
    target = store if stage == "write_sequence" else app
    monkeypatch.setattr(target, stage, AsyncMock(side_effect=error))

    async def run() -> None:
        with pytest.raises(RuntimeError) as failure:
            await app.execute_sample.local(route_task)
        assert failure.value.__cause__ is error
        platform = ModalSamplingTaskPlatform(
            InMemorySessionKeyValueStores(), AsyncMock()
        )
        call = AsyncMock()
        call.get.aio.side_effect = failure.value
        with patch.object(modal.FunctionCall, "from_id", return_value=call):
            state = await platform.retrieve("fc-1")
        assert state is not None
        assert state.status == SamplingTaskStatus.FAILED
        assert state.category == "server"
        assert state.error == "could not save stability capture"

    asyncio.run(run())


def test_concurrent_rollouts_share_capture_store_per_loop(
    monkeypatch: pytest.MonkeyPatch, route_task: dict
) -> None:
    app = importlib.import_module("spindle.providers.modal.app")
    monkeypatch.setattr(app, "current_app_id", lambda: "ap-test")
    stores = []

    async def sample(*args: object, capture_store: object, **kwargs: object) -> dict:
        assert isinstance(capture_store, app.ModalDictCaptureStore)
        stores.append(capture_store)
        await asyncio.sleep(0)
        return {"type": "sample"}

    monkeypatch.setattr(app, "sample_task", sample)

    async def run() -> None:
        await asyncio.gather(
            app.execute_sample.local(route_task),
            app.execute_sample.local({**route_task, "request_id": "r2"}),
        )

    asyncio.run(run())
    asyncio.run(run())
    assert stores[0] is stores[1] and stores[2] is stores[3]
    assert stores[0] is not stores[2]


TARGET_SHARDS = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
TARGET_INDEX = {
    "model.safetensors.index.json": json.dumps(
        {"weight_map": {"a": TARGET_SHARDS[0], "b": TARGET_SHARDS[1]}}
    )
}


def read_only_assets(
    monkeypatch: pytest.MonkeyPatch, root: Path, registry: InMemoryKeyValueStore
) -> tuple[SimpleNamespace, list[str]]:
    """Serve LORA_DEFINITION from a read-only volume at `root`; record volume calls."""
    modal_app = importlib.import_module("spindle.providers.modal.app")
    events: list[str] = []

    async def reload_vol() -> None:
        events.append("reload")

    async def commit_vol() -> None:
        events.append("commit")

    original = asyncio.run(modal_app.module_for(LORA_DEFINITION))
    definition = SimpleNamespace(
        definition_id=original.definition_id,
        weights_repo=original.weights_repo,
        asset_path=str(root / "target"),
        draft_asset_path=None,
        recipe=copy(original.recipe),
    )

    async def module_for(_definition_id: str, check: bool = False) -> SimpleNamespace:
        return definition

    async def definitions() -> list[SimpleNamespace]:
        return [definition]

    monkeypatch.setattr(modal_app, "ASSETS_READ_ONLY", True)
    monkeypatch.setattr(modal_app, "MODEL_ASSET_ROOT", str(root))
    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "module_for", module_for)
    monkeypatch.setattr(modal_app.DEPLOYMENTS, "definitions", definitions)
    monkeypatch.setattr(modal_app, "kick_trainer_reconciler", AsyncMock())
    monkeypatch.setattr(
        modal_app, "snapshot_download", lambda **_: events.append("download")
    )
    monkeypatch.setattr(
        modal_app,
        "model_assets",
        SimpleNamespace(
            reload=SimpleNamespace(aio=reload_vol),
            commit=SimpleNamespace(aio=commit_vol),
        ),
    )
    return definition, events


def write_files(directory: Path, files: dict[str, str]) -> None:
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / name).write_text(text)


@pytest.mark.parametrize("role", ["target", "draft"])
@pytest.mark.parametrize(
    ("files", "error"),
    [
        ({"model.safetensors": ""}, None),
        ({"pytorch_model.bin": ""}, None),
        ({**dict.fromkeys(TARGET_SHARDS, ""), **TARGET_INDEX}, None),
        (dict.fromkeys(TARGET_SHARDS, ""), None),
        (None, "no weight files"),
        ({}, "no weight files"),
        ({"training_args.bin": ""}, "no weight files"),
        (TARGET_INDEX, "missing model-00001-of-00002.safetensors, model-00002"),
        ({TARGET_SHARDS[0]: "", **TARGET_INDEX}, "missing model-00002-of-00002"),
        ({TARGET_SHARDS[0]: ""}, "1 of 00002"),
        (
            {"model.safetensors": "", "model.safetensors.index.json": "{"},
            "invalid weight index",
        ),
    ],
    ids=[
        "single-file",
        "single-bin",
        "indexed-shards",
        "shards-without-index",
        "no-directory",
        "config-only",
        "trainer-state-only",
        "index-only",
        "missing-indexed-shard",
        "missing-shard-without-index",
        "truncated-index",
    ],
)
def test_prepare_model_assets_read_only_requires_every_weight_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    role: str,
    files: dict[str, str] | None,
    error: str | None,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    definition, events = read_only_assets(monkeypatch, tmp_path, registry)
    if role == "draft":
        write_files(tmp_path / "target", {"model.safetensors": ""})
        definition.recipe.inference_draft_model = "org/draft"
        definition.draft_asset_path = str(tmp_path / "draft")
    if files is not None:
        write_files(tmp_path / role, {"config.json": "{}", **files})

    prepare = modal_app.prepare_model_assets.local(LORA_DEFINITION)
    if error is None:
        asyncio.run(prepare)
    else:
        with pytest.raises((FileNotFoundError, ValueError), match=error):
            asyncio.run(prepare)
    assert events == ["reload"]
    key = asyncio.run(modal_app._weights_ready_key(LORA_DEFINITION))
    assert (asyncio.run(registry.get(key)) is not None) == (error is None)


@pytest.mark.parametrize("environment", ["", "weights-env"])
def test_legacy_ready_key_does_not_vouch_for_an_empty_read_only_volume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, environment: str
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    prepare_model_assets = modal_app.prepare_model_assets
    registry = InMemoryKeyValueStore()
    spawned = weight_downloads(monkeypatch, registry, {})
    definition, _ = read_only_assets(monkeypatch, tmp_path, registry)
    monkeypatch.setitem(
        modal_app.PLATFORM["storage"], "assets_environment", environment
    )
    legacy_key = f"model_assets_ready:{LORA_DEFINITION}:{definition.weights_repo}@"

    async def run() -> None:
        await registry.put(legacy_key, 1.0)
        assert not await modal_app._weights_are_ready(LORA_DEFINITION)
        assert await modal_app._start_weights_download(LORA_DEFINITION) is not None
        with pytest.raises(FileNotFoundError, match="no weight files"):
            await prepare_model_assets.local(LORA_DEFINITION)
        assert not await modal_app._weights_are_ready(LORA_DEFINITION)

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION]


def test_ready_keys_do_not_carry_over_to_another_writable_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spawned = weight_downloads(monkeypatch, registry, {})
    repo = asyncio.run(modal_app.module_for(LORA_DEFINITION)).weights_repo

    async def run() -> None:
        await registry.put(f"model_assets_ready:{LORA_DEFINITION}:{repo}@", 1.0)
        await registry.put(await modal_app._weights_ready_key(LORA_DEFINITION), 1.0)
        monkeypatch.setitem(modal_app.PLATFORM["storage"], "assets", "other-volume")
        assert await modal_app._start_weights_download(LORA_DEFINITION) is not None

    asyncio.run(run())
    assert spawned == [LORA_DEFINITION]
