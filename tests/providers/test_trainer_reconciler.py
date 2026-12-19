import asyncio

from types import SimpleNamespace

import pytest

from spindle.control_plane import ControlPlane, FutureResolutionStatus
from spindle.providers.contracts import EngineInstance
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
)
from spindle.providers.modal import trainer_reconciler
from spindle.providers.modal.kv import ModalKeyValueStore
from spindle.providers.modal.trainer_reconciler import (
    RECONCILE_CALL_KEY,
    RECONCILE_RIGHT_PREFIX,
    RECONCILE_START_KEY,
    pending_reconciliations,
    reconcile_trainers,
    release_reconcile_call,
    request_reconcile,
)
from tests.spock_trace import Call, Recorder
from tests.support import EchoExecutor

DEFINITION = "qwen_full"


def test_trainer_reconciler_scales_and_places_up_to_cap() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(DEFINITION, EchoExecutor, max_models=1)
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        creations = [
            await plane.create_model(
                session_id=session.session_id,
                model_seq_id=index,
                definition_id=DEFINITION,
                spec={},
            )
            for index in range(3)
        ]

        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )

        assert plan.desired_instances == 2
        assert plan.active_instances == 2
        assert plan.pending_models == 1
        first = await plane.retrieve(creations[0].request_id)
        second = await plane.retrieve(creations[1].request_id)
        overflow = await plane.retrieve(creations[2].request_id)
        assert first.status == FutureResolutionStatus.COMPLETE
        assert second.status == FutureResolutionStatus.COMPLETE
        assert overflow.status == FutureResolutionStatus.PENDING
        placements = await kv.list_items("placement:")
        assert len({value["engine_instance_id"] for _, value in placements}) == 2

    asyncio.run(run())


def test_trainer_reconciler_stops_surplus_immediately() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(DEFINITION, EchoExecutor, max_models=1)
        plane = ControlPlane(kv, engines)
        sessions = [await plane.create_session() for _ in range(2)]
        creations = [
            await plane.create_model(
                session_id=session.session_id,
                model_seq_id=0,
                definition_id=DEFINITION,
                spec={},
            )
            for session in sessions
        ]
        await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )
        for creation in creations:
            await plane.retrieve(creation.request_id)

        await plane.close_session(sessions[1].session_id, "done")
        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )
        assert plan.active_instances == 1
        assert plan.draining_instances == 0
        assert (
            len(
                [
                    instance
                    for instance in await engines.list_instances()
                    if not instance.terminal
                ]
            )
            == 1
        )

    asyncio.run(run())


def test_trainer_reconciler_keeps_empty_engine_for_unplaced_demand() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(DEFINITION, EchoExecutor, max_models=1)
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        await plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )
        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )

        assert plan.active_instances == 1
        assert plan.draining_instances == 0
        assert not (await engines.get_instance("instance-1")).terminal

    asyncio.run(run())


def test_trainer_reconciler_respawns_when_demand_returns() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(DEFINITION, EchoExecutor, max_models=1)
        plane = ControlPlane(kv, engines)
        sessions = [await plane.create_session() for _ in range(2)]
        creations = [
            await plane.create_model(
                session_id=session.session_id,
                model_seq_id=0,
                definition_id=DEFINITION,
                spec={},
            )
            for session in sessions
        ]
        await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )
        for creation in creations:
            await plane.retrieve(creation.request_id)
        await plane.close_session(sessions[1].session_id, "done")
        await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )

        replacement_session = await plane.create_session()
        replacement = await plane.create_model(
            session_id=replacement_session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )

        assert plan.active_instances == 2
        assert plan.draining_instances == 0
        assert (
            await plane.retrieve(replacement.request_id)
        ).status == FutureResolutionStatus.COMPLETE

    asyncio.run(run())


def test_trainer_reconciler_replaces_empty_stale_revision_at_cap() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(
            DEFINITION,
            EchoExecutor,
            max_models=1,
            revision="old",
        )
        await engines.spawn_instance(DEFINITION)
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        await plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        engines.revision = "new"

        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision="new",
            maximum_instances=1,
        )

        live = [
            instance
            for instance in await engines.list_instances()
            if not instance.terminal
        ]
        assert plan.active_instances == 1
        assert len(live) == 1
        assert live[0].revision == "new"

    asyncio.run(run())


def test_unspecified_revision_keeps_running_engine_current() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(
            DEFINITION,
            EchoExecutor,
            max_models=8,
            revision="image-1",
        )
        await engines.spawn_instance(DEFINITION)
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        creation = await plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        assert (
            await plane.retrieve(creation.request_id)
        ).status == FutureResolutionStatus.COMPLETE

        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=1,
            models_per_instance=8,
            scale_up=False,
        )

        assert plan.active_instances == 1
        assert plan.draining_instances == 0
        instances = await engines.list_instances()
        assert len(instances) == 1
        assert instances[0].state == "running"
        assert instances[0].revision == "image-1"

    asyncio.run(run())


def test_concurrent_stateless_placement_uses_one_engine() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(DEFINITION, EchoExecutor, max_models=1)
        first = ControlPlane(kv, engines)
        second = ControlPlane(kv, engines)
        session = await first.create_session()
        creation = await first.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=2,
        )

        resolutions = await asyncio.gather(
            first.retrieve(creation.request_id),
            second.retrieve(creation.request_id),
        )

        assert {resolution.status for resolution in resolutions} <= {
            FutureResolutionStatus.COMPLETE,
            FutureResolutionStatus.PENDING,
        }
        assert FutureResolutionStatus.COMPLETE in {
            resolution.status for resolution in resolutions
        }
        instances = [
            instance
            for instance in await engines.list_instances()
            if not instance.terminal
        ]
        hosted = await asyncio.gather(
            *(
                engines.client(instance.instance_id).model_ids()
                for instance in instances
            )
        )
        assert sum(len(model_ids) for model_ids in hosted) == 1

    asyncio.run(run())


def test_trainer_reconciler_scales_without_a_cap() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(DEFINITION, EchoExecutor, max_models=1)
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        creations = [
            await plane.create_model(
                session_id=session.session_id,
                model_seq_id=index,
                definition_id=DEFINITION,
                spec={},
            )
            for index in range(5)
        ]

        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision=None,
            maximum_instances=None,
        )

        assert plan.desired_instances == 5
        assert plan.active_instances == 5
        assert plan.maximum_instances is None
        assert plan.pending_models == 0
        resolutions = [
            await plane.retrieve(creation.request_id) for creation in creations
        ]
        assert all(
            resolution.status == FutureResolutionStatus.COMPLETE
            for resolution in resolutions
        )

    asyncio.run(run())


def test_trainer_reconciler_cancels_stale_starting_instances_immediately() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(
            DEFINITION, EchoExecutor, max_models=1, revision="old"
        )
        stale = await engines.spawn_instance(DEFINITION)
        await engines.set_instance_state(stale.instance_id, "starting")
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        await plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        engines.revision = "new"

        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision="new",
            maximum_instances=1,
        )

        live = [
            instance
            for instance in await engines.list_instances()
            if not instance.terminal
        ]
        assert plan.active_instances == 1
        assert plan.converged
        assert [instance.revision for instance in live] == ["new"]

    asyncio.run(run())


def test_trainer_reconciler_drains_instead_of_killing_stale_starting_that_boots() -> (
    None
):
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        engines = LocalEnginePlatform(
            DEFINITION, EchoExecutor, max_models=1, revision="old"
        )
        stale = await engines.spawn_instance(DEFINITION)
        await engines.set_instance_state(stale.instance_id, "starting")
        plane = ControlPlane(kv, engines)
        session = await plane.create_session()
        creation = await plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={},
        )
        engines.revision = "new"

        real_get_instance = engines.get_instance
        booted = False
        model_id = None

        async def boot_before_cancel(instance_id: str) -> EngineInstance | None:
            nonlocal booted, model_id
            if instance_id == stale.instance_id and not booted:
                booted = True
                # Simulate the trainer booting and accepting the model before cancel runs.
                await engines.set_instance_state(stale.instance_id, "running")
                engines.revision = "old"
                resolved = await plane.retrieve(creation.request_id)
                assert resolved.status == FutureResolutionStatus.COMPLETE
                assert isinstance(resolved.result, dict)
                model_id = resolved.result["model_id"]
                engines.revision = "new"
            return await real_get_instance(instance_id)

        engines.get_instance = boot_before_cancel  # type: ignore[method-assign]

        plan = await reconcile_trainers(
            kv,
            engines,
            DEFINITION,
            revision="new",
            maximum_instances=1,
        )

        instance = await real_get_instance(stale.instance_id)
        assert instance is not None
        assert instance.state == "draining"
        assert await engines.client(stale.instance_id).model_ids() == (model_id,)
        assert plan.draining_instances == 1

    asyncio.run(run())


CLAIM_LEASE_SECONDS = 60


class ReconcileCallers:
    """Runs `request_reconcile` callers one claim-related call at a time."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.recorder = Recorder(
            lambda call: (
                call.kind == "spawn"
                or call.key in {RECONCILE_START_KEY, RECONCILE_CALL_KEY}
                or call.key.startswith(RECONCILE_RIGHT_PREFIX)
            )
        )
        self.recorder.replace_modal(monkeypatch)
        monkeypatch.setattr(trainer_reconciler, "shared_kv", lambda: self.recorder.kv)
        monkeypatch.setattr(trainer_reconciler, "time", self.recorder.clock)
        self.spawned: list[str] = []

    async def _spawn(self, delay: float) -> str:
        await self.recorder.effect("spawn")
        self.spawned.append(f"fc-{len(self.spawned) + 1}")
        return self.spawned[-1]

    async def start(self, caller: str) -> None:
        await self.recorder.start(caller, request_reconcile(self._spawn, DEFINITION))

    async def until_waiting(self, caller: str, kind: str, key: str = "") -> None:
        while (call := self.recorder.waiting(caller)) is not None and (
            call.kind,
            call.key,
        ) != (kind, key):
            await self.recorder.step(caller)

    async def past(self, caller: str, kind: str, key: str) -> Call:
        while True:
            call = await self.recorder.step(caller)
            if (call.kind, call.key) == (kind, key):
                return call

    async def finish(self, caller: str) -> object:
        await self.recorder.finish(caller)
        return self.recorder.outcome(caller)

    async def claim(self) -> object:
        return (await self.recorder.snapshot()).get(RECONCILE_START_KEY)

    async def dead_owner(self) -> None:
        """A caller that died holding the claim, a lease ago."""
        await self.start("dead")
        await self.until_waiting("dead", "spawn")
        await self.recorder.kill("dead")
        self.recorder.clock.now += CLAIM_LEASE_SECONDS


def test_stalled_reconcile_caller_keeps_its_successors_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        callers = ReconcileCallers(monkeypatch)
        await callers.start("stalled")
        await callers.until_waiting("stalled", "spawn")
        callers.recorder.clock.now += CLAIM_LEASE_SECONDS
        await callers.start("successor")
        await callers.until_waiting("successor", "spawn")
        successor_claim = await callers.claim()
        assert successor_claim is not None

        await callers.finish("stalled")

        assert await callers.claim() == successor_claim
        await callers.finish("successor")
        assert not [
            key
            for key in await callers.recorder.snapshot()
            if key == RECONCILE_START_KEY or key.startswith(RECONCILE_RIGHT_PREFIX)
        ]

    asyncio.run(run())


def test_two_callers_removing_one_stale_claim_spawn_one_reconciler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        callers = ReconcileCallers(monkeypatch)
        await callers.dead_owner()
        for caller in ("first", "second"):
            await callers.start(caller)
            await callers.past(caller, "put_if_absent", RECONCILE_START_KEY)
        await callers.until_waiting("first", "spawn")
        first_claim = await callers.claim()

        assert await callers.finish("second") is None

        assert await callers.claim() == first_claim
        assert await callers.finish("first") == "fc-1"
        assert callers.spawned == ["fc-1"]

    asyncio.run(run())


def test_caller_that_checked_before_a_spawn_does_not_spawn_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        callers = ReconcileCallers(monkeypatch)
        await callers.start("early")
        await callers.past("early", "get", RECONCILE_CALL_KEY)
        await callers.start("spawner")
        assert await callers.finish("spawner") == "fc-1"

        assert await callers.finish("early") is None
        assert callers.spawned == ["fc-1"]

    asyncio.run(run())


def test_claim_recovers_after_a_caller_dies_while_removing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        callers = ReconcileCallers(monkeypatch)
        await callers.dead_owner()
        await callers.start("dies-removing")
        await callers.until_waiting("dies-removing", "get", RECONCILE_START_KEY)
        await callers.recorder.kill("dies-removing")

        await callers.start("too-early")
        assert await callers.finish("too-early") is None
        callers.recorder.clock.now += CLAIM_LEASE_SECONDS
        await callers.start("recovers")
        assert await callers.finish("recovers") == "fc-1"
        assert await callers.claim() is None

    asyncio.run(run())


async def _value(value: object) -> object:
    return value


def test_put_if_absent_returning_none_retries_without_deleting_live_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(
            lambda call: call.kind == "spawn" or call.key == RECONCILE_START_KEY,
            split_put_if_absent=True,
        )
        values: dict[str, object] = {
            RECONCILE_START_KEY: {"token": "old", "created_at": recorder.clock.now}
        }

        async def dict_get(key: str) -> object | None:
            return await recorder.call(
                "get_after_put", key, None, lambda: _value(values.get(key))
            )

        async def dict_put(
            key: str, value: object, *, skip_if_exists: bool = False
        ) -> bool:
            async def apply() -> bool:
                if skip_if_exists and key in values:
                    return False
                values[key] = value
                return True

            return bool(await recorder.call("put_if_absent", key, value, apply))

        async def dict_pop(key: str, default: object = None) -> object:
            async def apply() -> object:
                return values.pop(key, default)

            return await recorder.call("delete", key, None, apply)

        fake_dict = SimpleNamespace(
            get=SimpleNamespace(aio=dict_get),
            put=SimpleNamespace(aio=dict_put),
            pop=SimpleNamespace(aio=dict_pop),
        )
        store = ModalKeyValueStore(fake_dict)  # ty: ignore[invalid-argument-type]
        monkeypatch.setattr(trainer_reconciler, "shared_kv", lambda: store)
        monkeypatch.setattr(trainer_reconciler, "time", recorder.clock)
        recorder.replace_modal(monkeypatch)
        spawned: list[str] = []

        async def spawn(_delay: float) -> str:
            await recorder.effect("spawn")
            spawned.append(f"fc-{len(spawned) + 1}")
            return spawned[-1]

        await recorder.start("loser", request_reconcile(spawn, DEFINITION))
        await recorder.step("loser")  # put(skip_if_exists=True) fails on "old"
        # "old" is released before loser's follow-up get(), producing InsertResult(False, None).
        del values[RECONCILE_START_KEY]
        await recorder.step(
            "loser"
        )  # get() returns None; loser retries instead of deleting

        await recorder.start("winner", request_reconcile(spawn, DEFINITION))
        await recorder.step("winner")  # winner inserts its live claim
        winner_claim = values[RECONCILE_START_KEY]
        assert isinstance(winner_claim, dict) and winner_claim["token"] != "old"

        # Stepping loser must not delete winner's live claim or touch right:None.
        await recorder.finish("loser")
        assert values.get(RECONCILE_START_KEY) == winner_claim
        assert f"{RECONCILE_RIGHT_PREFIX}None" not in values
        await recorder.finish("winner")
        assert spawned == ["fc-1"]

    asyncio.run(run())


def test_non_spawning_claim_holder_rechecks_after_release_for_pending_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        callers = ReconcileCallers(monkeypatch)
        # `slow` checks liveness (none), then stalls before taking the claim.
        await callers.start("slow")
        await callers.until_waiting("slow", "put_if_absent", RECONCILE_START_KEY)

        # `first` spawns fc-1 and releases its claim.
        await callers.start("first")
        assert await callers.finish("first") == "fc-1"

        # `slow` acquires the claim, sees fc-1 live on its in-claim recheck, and
        # pauses right before deleting its claim.
        await callers.until_waiting("slow", "delete", RECONCILE_START_KEY)

        # fc-1 finishes and releases the call key.
        await release_reconcile_call("fc-1")
        callers.recorder.finished_calls.add("fc-1")

        # `late` writes a new request while `slow` holds the claim, backs off, and returns.
        await callers.start("late")
        assert await callers.finish("late") is None
        assert await pending_reconciliations()

        # `slow` finishes releasing, rechecks after release, and spawns fc-2 for `late`.
        assert await callers.finish("slow") == "fc-2"
        assert callers.spawned == ["fc-1", "fc-2"]

    asyncio.run(run())


def test_reconciler_self_kick_ignores_late_published_own_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        callers = ReconcileCallers(monkeypatch)
        # Reconciler fc-self is still executing its own tail when spawner writes fc-self late.
        await callers.recorder.values.put(RECONCILE_CALL_KEY, "fc-self")
        monkeypatch.setattr(
            trainer_reconciler.modal, "current_function_call_id", lambda: "fc-self"
        )
        await callers.start("self-kick")
        assert await callers.finish("self-kick") == "fc-1"
        assert callers.spawned == ["fc-1"]

    asyncio.run(run())
