import asyncio
import time
from unittest.mock import AsyncMock, patch

import modal
import pytest

from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal.engines import (
    EngineInstanceRecord,
    ModalEnginePlatform,
    call_key,
    current_instance_key,
    instance_key,
    revision_key,
)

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
