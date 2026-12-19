import asyncio
import time
from collections.abc import Coroutine
from unittest.mock import AsyncMock, patch

import modal
import pytest

from spindle.engine import Engine
from spindle.errors import RecordNotFound
from spindle.providers.contracts import EngineInstance
from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal import engines, serve
from spindle.providers.modal.engines import (
    EngineInstanceRecord,
    ModalEnginePlatform,
    call_key,
    current_instance_key,
    instance_key,
    revision_key,
)
from spindle.providers.modal.trainer_reconciler import reconcile_trainers
from tests.spock_trace import Recorder
from tests.support import EchoExecutor

DEFINITION = "qwen3_test"


def recording_platform() -> tuple[
    ModalEnginePlatform,
    InMemoryKeyValueStore,
    list[str],
]:
    kv = InMemoryKeyValueStore()
    spawned: list[str] = []

    async def spawn(definition_id: str, instance_id: str) -> str:
        spawned.append(instance_id)
        return f"fc-{instance_id}"

    return ModalEnginePlatform(kv, spawn), kv, spawned


def test_spawn_instance_adds_replicas() -> None:
    async def run() -> None:
        platform, kv, spawned = recording_platform()
        first = await platform.spawn_instance(DEFINITION)
        second = await platform.spawn_instance(DEFINITION)
        assert spawned == [first.instance_id, second.instance_id]
        assert first.instance_id != second.instance_id
        assert await kv.get(current_instance_key(DEFINITION)) is None
        assert await kv.get(instance_key(first.instance_id)) is not None
        assert await kv.get(instance_key(second.instance_id)) is not None

    asyncio.run(run())


def test_first_ensure_spawns_and_commits_call_record() -> None:
    async def run() -> None:
        platform, kv, spawned = recording_platform()
        instance = await platform.ensure_instance(DEFINITION)
        assert spawned == [instance.instance_id]
        assert instance.state == "starting"
        assert await kv.get(current_instance_key(DEFINITION)) == instance.instance_id
        assert (
            await kv.get(call_key(instance.instance_id)) == f"fc-{instance.instance_id}"
        )

    asyncio.run(run())


def test_claimed_but_never_spawned_instance_is_replaced() -> None:
    async def run() -> None:
        platform, kv, spawned = recording_platform()
        await kv.put(current_instance_key(DEFINITION), "engine-ghost")
        instance = await platform.ensure_instance(DEFINITION)
        assert instance.instance_id != "engine-ghost"
        assert spawned == [instance.instance_id]
        assert await kv.get(current_instance_key(DEFINITION)) == instance.instance_id

    asyncio.run(run())


async def probed_state(kv: InMemoryKeyValueStore, poll_error: Exception) -> str:
    platform = ModalEnginePlatform(kv, AsyncMock())
    record = EngineInstanceRecord(
        instance_id="engine-a",
        definition_id=DEFINITION,
        revision="img-1",
        state="running",
        call_id="fc-engine-a",
    )
    await kv.put(instance_key("engine-a"), record.model_dump(mode="json"))
    call = AsyncMock()
    call.get.aio.side_effect = poll_error
    with patch.object(modal.FunctionCall, "from_id", return_value=call):
        return (await platform.get_instance("engine-a")).state


def test_stop_instance_cancels_via_record_call_id_fallback() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        platform = ModalEnginePlatform(kv, AsyncMock())
        record = EngineInstanceRecord(
            instance_id="engine-a",
            definition_id=DEFINITION,
            revision="img-1",
            state="running",
            call_id="fc-engine-a",
        )
        await kv.put(instance_key("engine-a"), record.model_dump(mode="json"))
        call = AsyncMock()
        with patch.object(modal.FunctionCall, "from_id", return_value=call) as from_id:
            await platform.stop_instance("engine-a")
        from_id.assert_called_once_with("fc-engine-a")
        call.cancel.aio.assert_awaited_once_with(terminate_containers=True)
        assert await kv.get(instance_key("engine-a")) is None

    asyncio.run(run())


def test_client_is_rebuilt_when_instance_reregisters() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        platform = ModalEnginePlatform(kv, AsyncMock())
        record = EngineInstanceRecord(
            instance_id="engine-a",
            definition_id=DEFINITION,
            revision="img-1",
            state="running",
            call_id="fc-engine-a",
            url="http://old-tunnel",
            token="old",
        )
        await kv.put(instance_key("engine-a"), record.model_dump(mode="json"))
        call = AsyncMock()
        call.get.aio.side_effect = TimeoutError()
        with patch.object(modal.FunctionCall, "from_id", return_value=call):
            assert (await platform.get_instance("engine-a")).boot_id == ""
            first = platform.client("engine-a")
            assert platform.client("engine-a") is first
            restarted = record.model_copy(
                update={"url": "http://new-tunnel", "token": "new", "boot_id": "b2"}
            )
            await kv.put(instance_key("engine-a"), restarted.model_dump(mode="json"))
            assert (await platform.get_instance("engine-a")).boot_id == "b2"
            second = platform.client("engine-a")
        assert second is not first
        assert str(second.http.base_url) == "http://new-tunnel"
        assert second.http.headers["authorization"] == "Bearer new"

    asyncio.run(run())


def test_transient_poll_errors_are_not_death_verdicts() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        state = await probed_state(kv, modal.exception.ConnectionError("blip"))
        assert state == "running"
        state = await probed_state(kv, RuntimeError("call outcome"))
        assert state == "dead"

    asyncio.run(run())


def test_concurrent_instance_reads_share_only_pending_liveness_check():
    async def run():
        platform, kv, _ = recording_platform()
        record = EngineInstanceRecord(
            instance_id="shared",
            definition_id=DEFINITION,
            revision="one",
            state="running",
            call_id="fc-shared",
        )
        await kv.put(instance_key("shared"), record.model_dump(mode="json"))
        entered, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def poll(*args, **kwargs):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            raise TimeoutError

        call = AsyncMock()
        call.get.aio.side_effect = poll
        with patch.object(modal.FunctionCall, "from_id", return_value=call):
            first = asyncio.create_task(platform.get_instance("shared"))
            await entered.wait()
            second = asyncio.create_task(platform.get_instance("shared"))
            # Yield so the second waiter joins the pending read before cancellation.
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            release.set()
            assert (await second).state == "running"
            assert calls == 1
            # No cache survives completion; the next read must see a restart.
            restarted = record.model_copy(update={"boot_id": "new-boot"})
            await kv.put(instance_key("shared"), restarted.model_dump(mode="json"))
            assert (await platform.get_instance("shared")).boot_id == "new-boot"
            assert calls == 2

    asyncio.run(run())


def test_failed_shared_instance_read_reaches_all_waiters_and_can_retry():
    async def run():
        platform, kv, _ = recording_platform()
        entered, release = asyncio.Event(), asyncio.Event()
        failure = RuntimeError("instance store unavailable")

        async def fail_read(key):
            entered.set()
            await release.wait()
            raise failure

        with patch.object(kv, "get", side_effect=fail_read) as get:
            first = asyncio.create_task(platform.get_instance("shared"))
            await entered.wait()
            second = asyncio.create_task(platform.get_instance("shared"))
            # Yield so both callers await the same read before it fails.
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, second, return_exceptions=True)
            assert results == [failure, failure]
            get.assert_awaited_once_with(instance_key("shared"))

        # A later read must reach the store again rather than reuse the failure.
        record = EngineInstanceRecord(
            instance_id="shared",
            definition_id=DEFINITION,
            revision="one",
            state="running",
            boot_id="recovered-boot",
        )
        await kv.put(instance_key("shared"), record.model_dump(mode="json"))
        assert (await platform.get_instance("shared")).boot_id == "recovered-boot"

    asyncio.run(run())


def test_spawn_instance_records_spawn_time() -> None:
    async def run() -> None:
        platform, kv, _ = recording_platform()
        before = time.time()
        instance = await platform.spawn_instance(DEFINITION)
        record = await kv.get(instance_key(instance.instance_id))
        assert before <= record["spawned_at"] <= time.time()
        assert record["started_at"] is None
        assert record["ready_at"] is None
        assert record["startup"] is None

    asyncio.run(run())


def test_modal_engine_platform_records_and_filters_by_revision() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        current_rev = "rev-old"

        async def spawn(_definition_id: str, instance_id: str) -> str:
            return f"call-{instance_id}"

        async def revision_for(_definition_id: str) -> str:
            return current_rev

        platform = ModalEnginePlatform(kv, spawn, revision_for)
        with patch.object(platform, "_call_finished", AsyncMock(return_value=False)):
            old = await platform.spawn_instance(DEFINITION)
            assert old.revision == "rev-old"
            await platform.set_instance_state(old.instance_id, "running")
            assert [
                i.instance_id for i in await platform.active_instances(DEFINITION)
            ] == [old.instance_id]

            # After a rolling deploy changes revision, stale trainers stop receiving new placements.
            current_rev = "rev-new"
            assert await platform.active_instances(DEFINITION) == ()
            new = await platform.spawn_instance(DEFINITION)
            assert new.revision == "rev-new"
            assert [
                i.instance_id for i in await platform.active_instances(DEFINITION)
            ] == [new.instance_id]

    asyncio.run(run())


@pytest.mark.parametrize(
    "overwritten_revision",
    ["im-old-trainer-app", "0123456789abcdef"],
)
def test_stored_spawn_revision_overrides_trainer_record(
    overwritten_revision: str,
) -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        spawned_rev = "fedcba9876543210"
        expected_rev = spawned_rev

        async def spawn(_definition_id: str, instance_id: str) -> tuple[str, str]:
            return f"call-{instance_id}", spawned_rev

        async def revision_for(_definition_id: str) -> str:
            return expected_rev

        platform = ModalEnginePlatform(kv, spawn, revision_for)
        with patch.object(platform, "_call_finished", AsyncMock(return_value=False)):
            spawned = await platform.spawn_instance(DEFINITION)
            assert await kv.get(revision_key(spawned.instance_id)) == spawned_rev
            # Simulate an unrefreshed trainer app overwriting revision with an older format or hash.
            overwritten = EngineInstanceRecord(
                instance_id=spawned.instance_id,
                definition_id=DEFINITION,
                revision=overwritten_revision,
                state="running",
                call_id=f"call-{spawned.instance_id}",
            )
            await kv.put(
                instance_key(spawned.instance_id), overwritten.model_dump(mode="json")
            )
            # A pre-upgrade trainer has no engine_revision key and must still look stale.
            pre_upgrade = EngineInstanceRecord(
                instance_id="engine-pre-upgrade",
                definition_id=DEFINITION,
                revision=overwritten_revision,
                state="running",
                call_id="call-pre-upgrade",
            )
            await kv.put(
                instance_key("engine-pre-upgrade"), pre_upgrade.model_dump(mode="json")
            )

            assert (await platform.get_instance(spawned.instance_id)).revision == (
                spawned_rev
            )
            assert (await platform.get_instance("engine-pre-upgrade")).revision == (
                overwritten_revision
            )
            assert [
                i.instance_id for i in await platform.active_instances(DEFINITION)
            ] == [spawned.instance_id]

            # Once the frontend's expected revision changes, the running instance is stale.
            expected_rev = "1111222233334444"
            assert await platform.active_instances(DEFINITION) == ()
            assert (
                await platform.set_instance_state(spawned.instance_id, "draining")
            ).revision == spawned_rev

        with patch.object(modal.FunctionCall, "from_id", return_value=AsyncMock()):
            await platform.stop_instance(spawned.instance_id)
        assert await kv.get(revision_key(spawned.instance_id)) is None

    asyncio.run(run())


def test_ensure_instance_replaces_stale_revision_and_uses_spawned_revision() -> None:
    async def run() -> None:
        kv = InMemoryKeyValueStore()
        current_rev = "rev-1"
        spawn_rev = "rev-1"

        async def spawn(_definition_id: str, instance_id: str) -> tuple[str, str]:
            return f"call-{instance_id}", spawn_rev

        async def revision_for(_definition_id: str) -> str:
            return current_rev

        platform = ModalEnginePlatform(kv, spawn, revision_for)
        with patch.object(platform, "_call_finished", AsyncMock(return_value=False)):
            first = await platform.ensure_instance(DEFINITION)
            assert first.revision == "rev-1"
            assert (await platform.ensure_instance(DEFINITION)).instance_id == (
                first.instance_id
            )

            # A rolling deploy changes the expected revision; ensure_instance spawns a new one.
            current_rev = "rev-2"
            spawn_rev = "rev-2"
            second = await platform.ensure_instance(DEFINITION)
            assert second.instance_id != first.instance_id
            assert second.revision == "rev-2"

            # Spawned revision from spawn() wins over a concurrent revision_for() change.
            current_rev = "rev-3"
            spawn_rev = "rev-2"
            third = await platform.spawn_instance(DEFINITION)
            assert third.revision == "rev-2"
            assert await kv.get(revision_key(third.instance_id)) == "rev-2"

    asyncio.run(run())


TRAINER_CALL = "fc-trainer"


async def _served_instance(
    recorder: Recorder, revision: str = ""
) -> tuple[ModalEnginePlatform, str]:
    """A platform and one instance whose trainer waits in its HTTP server."""

    async def spawn(definition_id: str, instance_id: str) -> tuple[str, str]:
        return TRAINER_CALL, revision

    platform = ModalEnginePlatform(recorder.kv, spawn)
    instance_id = (await platform.spawn_instance(DEFINITION)).instance_id
    await recorder.start("boot-1", _serve_engine(recorder, instance_id))
    return platform, instance_id


def _serve_engine(recorder: Recorder, instance_id: str) -> Coroutine[None, None, None]:
    async def make_server() -> Engine:
        return Engine(EchoExecutor())

    return serve.serve_engine(
        recorder.kv,
        make_server,
        definition_id=DEFINITION,
        revision="",
        instance_id=instance_id,
        notify_reconciler=False,
    )


def test_stopped_instance_stays_gone_after_a_late_trainer_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(lambda call: call.kind == "serve")
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        monkeypatch.setattr(engines, "time", recorder.clock)
        platform, instance_id = await _served_instance(recorder)
        running = await platform.get_instance(instance_id)
        assert running is not None and running.state == "running"

        await platform.stop_instance(instance_id)
        await recorder.finish("boot-1")
        assert (await recorder.snapshot())[instance_key(instance_id)]["state"] == (
            "stopped"
        )

        assert await platform.get_instance(instance_id) is None
        assert await platform.list_instances() == ()
        remaining = [
            key
            for key in await recorder.snapshot()
            if instance_id in key and not key.startswith("engine_stopped:")
        ]
        assert remaining == []

    asyncio.run(run())


def test_drained_instance_stays_drained_when_its_trainer_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(lambda call: call.kind == "serve")
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        platform, instance_id = await _served_instance(recorder, revision="old")
        monkeypatch.setattr(
            platform,
            "client",
            lambda instance_id: AsyncMock(model_ids=AsyncMock(return_value=("m",))),
        )

        plan = await reconcile_trainers(
            recorder.kv, platform, DEFINITION, revision="new", maximum_instances=1
        )
        assert plan.draining_instances == 1
        await recorder.kill("boot-1")
        await recorder.start("boot-2", _serve_engine(recorder, instance_id))

        restarted = await platform.get_instance(instance_id)
        assert restarted is not None and restarted.state == "draining"

    asyncio.run(run())


def test_drain_racing_a_trainer_restart_keeps_the_new_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(
            lambda call: (
                call.kind == "serve" or (call.actor == "drain" and call.kind == "put")
            )
        )
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        platform, instance_id = await _served_instance(recorder)

        await recorder.start(
            "drain", platform.set_instance_state(instance_id, "draining")
        )
        await recorder.kill("boot-1")
        await recorder.start("boot-2", _serve_engine(recorder, instance_id))
        await recorder.finish("drain")

        drained = await platform.get_instance(instance_id)
        assert drained is not None and drained.state == "draining"
        record = (await recorder.snapshot())[instance_key(instance_id)]
        assert record["url"] == "https://trainer-2.example"

    asyncio.run(run())


def test_drain_racing_stop_fails_and_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(
            lambda call: (
                call.kind == "serve" or (call.actor == "drain" and call.kind == "put")
            )
        )
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        platform, instance_id = await _served_instance(recorder)

        await recorder.start(
            "drain", platform.set_instance_state(instance_id, "draining")
        )
        await platform.stop_instance(instance_id)
        await recorder.finish("drain")

        with pytest.raises(RecordNotFound):
            recorder.outcome("drain")
        assert await platform.list_instances() == ()
        assert not [
            key
            for key in await recorder.snapshot()
            if key.startswith(("engine_instance:", "engine_state:"))
        ]

    asyncio.run(run())


def test_concurrent_replacement_hands_out_one_trainer_and_cancels_the_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(lambda call: call.kind == "spawn")
        recorder.replace_modal(monkeypatch)
        spawned: list[str] = []

        async def spawn(definition_id: str, instance_id: str) -> str:
            await recorder.effect("spawn")
            spawned.append(instance_id)
            return f"fc-{instance_id}"

        def platform() -> ModalEnginePlatform:
            return ModalEnginePlatform(recorder.kv, spawn)

        dead = await platform().ensure_instance(DEFINITION)
        recorder.finished_calls.add(f"fc-{dead.instance_id}")
        for caller in ("a", "b"):
            await recorder.start(caller, platform().ensure_instance(DEFINITION))
        for caller in ("a", "b"):
            await recorder.finish(caller)

        handed_out = recorder.outcome("a")
        assert isinstance(handed_out, EngineInstance)
        assert recorder.outcome("b") == handed_out
        assert [
            instance_id
            for instance_id in spawned
            if f"fc-{instance_id}" not in recorder.finished_calls
        ] == [handed_out.instance_id]

    asyncio.run(run())


def test_stopping_a_replaced_instance_keeps_its_replacement_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(
            lambda call: call.actor == "stop" and call.key.startswith("engine_current:")
        )
        recorder.replace_modal(monkeypatch)
        platform, _, spawned = recording_platform()
        platform.kv = recorder.kv
        dead = await platform.ensure_instance(DEFINITION)
        recorder.finished_calls.add(f"fc-{dead.instance_id}")

        await recorder.start("stop", platform.stop_instance(dead.instance_id))
        if not recorder.finished("stop"):
            await recorder.step("stop")
        replacement = await platform.ensure_instance(DEFINITION)
        await recorder.finish("stop")

        assert await platform.ensure_instance(DEFINITION) == replacement
        assert len(spawned) == 2

    asyncio.run(run())


def test_stopped_instance_stays_gone_under_transient_poll_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(lambda call: call.kind == "serve")
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        monkeypatch.setattr(engines, "time", recorder.clock)
        platform, instance_id = await _served_instance(recorder)

        await platform.stop_instance(instance_id)
        # Simulate a late trainer "running" write combined with a transient Modal poll error.
        late = EngineInstanceRecord(
            instance_id=instance_id,
            definition_id=DEFINITION,
            revision="",
            state="running",
            call_id=TRAINER_CALL,
            url="https://trainer-late.example",
            token="late",
        )
        await recorder.values.put(
            instance_key(instance_id), late.model_dump(mode="json")
        )

        failing_call = AsyncMock()
        failing_call.get.aio.side_effect = modal.exception.ConnectionError("blip")
        with patch.object(modal.FunctionCall, "from_id", return_value=failing_call):
            assert await platform.get_instance(instance_id) is None

    asyncio.run(run())


def test_ensure_instance_replaces_stopped_pointer_while_call_poll_lags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        platform, kv, spawned = recording_platform()
        first = await platform.ensure_instance(DEFINITION)
        # Simulate another frontend replica that cached the old call id while Modal
        # cancel propagation lags (poll still raises TimeoutError).
        other_frontend = ModalEnginePlatform(kv, platform.spawn)
        other_frontend._call_ids[first.instance_id] = f"fc-{first.instance_id}"

        call = AsyncMock()
        call.get.aio.side_effect = TimeoutError
        with patch.object(modal.FunctionCall, "from_id", return_value=call):
            await platform.stop_instance(first.instance_id)
            replacement = await other_frontend.ensure_instance(DEFINITION)

        assert replacement.instance_id != first.instance_id
        assert len(spawned) == 2

    asyncio.run(run())


def test_failed_cancel_keeps_running_trainer_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(lambda call: call.kind == "serve")
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        platform, instance_id = await _served_instance(recorder)

        recorder.fail_cancel = True
        await platform.stop_instance(instance_id)

        listed = await platform.list_instances()
        assert [(i.instance_id, i.state) for i in listed] == [(instance_id, "running")]
        assert engines.stopped_key(instance_id) not in await recorder.snapshot()

    asyncio.run(run())


def test_crashed_stop_instance_cleans_scanned_keys_and_never_resurrects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(
            lambda call: (
                call.actor == "stop"
                and call.kind == "delete"
                and call.key.startswith("engine_call:")
            )
        )
        recorder.replace_modal(monkeypatch)
        spawned: list[str] = []

        async def spawn(definition_id: str, instance_id: str) -> tuple[str, str]:
            spawned.append(instance_id)
            return f"fc-{instance_id}", "rev-1"

        async def rev(_definition_id: str) -> str:
            return "rev-1"

        platform = ModalEnginePlatform(recorder.kv, spawn, rev)
        first = await platform.ensure_instance(DEFINITION)
        # Crash stop_instance right after it writes engine_stopped, before deleting keys.
        await recorder.start("stop", platform.stop_instance(first.instance_id))
        await recorder.kill("stop")
        assert engines.stopped_key(first.instance_id) in await recorder.snapshot()

        assert await platform.list_instances() == ()
        leaked = {
            k: v
            for k, v in (await recorder.snapshot()).items()
            if first.instance_id in k and not k.startswith("engine_stopped:")
        }
        assert leaked == {}

        fresh = ModalEnginePlatform(recorder.kv, spawn, rev)
        failing_call = AsyncMock()
        failing_call.get.aio.side_effect = modal.exception.ConnectionError("blip")
        with patch.object(modal.FunctionCall, "from_id", return_value=failing_call):
            replacement = await fresh.ensure_instance(DEFINITION)
        assert replacement.instance_id != first.instance_id

    asyncio.run(run())


def test_get_instance_coalescing_ignores_stale_read_after_drain_or_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def poll(*_args: object, **_kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await release.wait()
            raise TimeoutError

        platform, kv, _ = recording_platform()
        call = AsyncMock()
        call.get.aio.side_effect = poll
        with patch.object(modal.FunctionCall, "from_id", return_value=call):
            instance = await platform.spawn_instance(DEFINITION)
            first_read = asyncio.create_task(
                platform.get_instance(instance.instance_id)
            )
            await entered.wait()

            await platform.set_instance_state(instance.instance_id, "draining")
            after_drain = await platform.get_instance(instance.instance_id)
            assert after_drain is not None and after_drain.state == "draining"

            await platform.stop_instance(instance.instance_id)
            after_stop = await platform.get_instance(instance.instance_id)
            assert after_stop is None

            release.set()
            await first_read
            assert instance.instance_id not in platform._records

    asyncio.run(run())


def test_dead_trainer_stays_dead_under_transient_poll_error() -> None:
    async def run() -> None:
        platform, _, _ = recording_platform()
        instance = await platform.spawn_instance(DEFINITION)
        call = AsyncMock()
        with patch.object(modal.FunctionCall, "from_id", return_value=call):
            first = await platform.get_instance(instance.instance_id)
            assert first is not None and first.state == "dead"

            call.get.aio.side_effect = modal.exception.ConnectionError("blip")
            polls_before = call.get.aio.await_count
            again = await platform.get_instance(instance.instance_id)
            assert again is not None and again.state == "dead"
            assert await platform.active_instances(DEFINITION) == ()
            assert call.get.aio.await_count == polls_before

    asyncio.run(run())


def test_set_instance_state_does_not_resurrect_stopped_or_roll_back_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        recorder = Recorder(
            lambda call: (
                call.kind == "serve"
                or (call.actor == "drain" and call.key.startswith("engine_revision:"))
            )
        )
        recorder.replace_modal(monkeypatch, TRAINER_CALL)
        platform, instance_id = await _served_instance(recorder)
        assert await platform.get_instance(instance_id) is not None

        await recorder.start(
            "drain", platform.set_instance_state(instance_id, "draining")
        )
        await platform.stop_instance(instance_id)
        await recorder.finish("drain")
        assert instance_id not in platform._records
        with pytest.raises(RecordNotFound):
            platform.client(instance_id)

    asyncio.run(run())
