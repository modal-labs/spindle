from __future__ import annotations

import logging
import math
import time
import uuid
from collections.abc import Awaitable, Callable

import modal
from pydantic import BaseModel

from spindle.control_plane.records import (
    ModelRecord,
    PlacementRecord,
    SessionClosedRecord,
)
from spindle.providers.contracts import (
    EngineInstance,
    EnginePlatform,
    KeyValueStore,
)

from .kv import shared_kv

RECONCILE_CALL_KEY = "trainer_reconcile:call"
# Versioned so un-redeployed trainer apps cannot run unfenced deletes against it.
RECONCILE_START_KEY = "trainer_reconcile:start_v2"
RECONCILE_RIGHT_PREFIX = "trainer_reconcile_right:"
RECONCILE_STARTED_AT_KEY = "trainer_reconcile:started_at"
RECONCILE_REQUEST_PREFIX = "trainer_reconcile_request:"
RECONCILE_COMPLETE_PREFIX = "trainer_reconcile_complete:"
TRAINER_PLAN_PREFIX = "trainer_plan:"
RECONCILE_DEBOUNCE_SECONDS = 5.0
RECONCILE_CLAIM_SECONDS = 60.0

_log = logging.getLogger(__name__)


class TrainerPlanRecord(BaseModel):
    definition_id: str
    observed_at: float
    live_models: int
    desired_instances: int
    maximum_instances: int | None
    active_instances: int
    starting_instances: int
    draining_instances: int
    pending_models: int
    converged: bool
    updated_at: float


def trainer_plan_key(definition_id: str) -> str:
    return f"{TRAINER_PLAN_PREFIX}{definition_id}"


def _stamp() -> dict[str, object]:
    return {"token": uuid.uuid4().hex, "created_at": time.time()}


def _younger_than(stamp: object, seconds: float) -> bool:
    return (
        isinstance(stamp, dict)
        and time.time() - float(stamp.get("created_at", 0)) < seconds
    )


async def _reconciler_live(store: KeyValueStore) -> bool:
    call_id = await store.get(RECONCILE_CALL_KEY)
    if call_id is None or str(call_id) == modal.current_function_call_id():
        return False
    return not await _call_finished(str(call_id))


async def _delete_claim(store: KeyValueStore, claim: object) -> bool:
    """Delete `claim` from the start key unless another caller is already doing so.

    The store has no compare-and-delete, so the first caller to create a key named
    after the claim's token is the only one that deletes it. A caller that dies in
    between leaves that key to go stale; the next caller then takes the key named
    after the dead caller's token instead.
    """
    if not isinstance(claim, dict) or not isinstance(claim.get("token"), str):
        return False
    right = _stamp()
    holder: object = claim
    while True:
        if not isinstance(holder, dict) or not isinstance(holder.get("token"), str):
            return False
        token = holder["token"]
        key = f"{RECONCILE_RIGHT_PREFIX}{token}"
        taken = await store.put_if_absent(key, right)
        if taken.created:
            break
        if taken.value is None:
            # The right key was deleted between put(skip_if_exists=True) and get.
            continue
        if _younger_than(taken.value, RECONCILE_CLAIM_SECONDS):
            return False
        holder = taken.value
    if await store.get(RECONCILE_START_KEY) == claim:
        await store.delete(RECONCILE_START_KEY)
    await store.delete(key)
    return True


async def request_reconcile(
    spawn: Callable[[float], Awaitable[str]],
    definition_id: str,
) -> str | None:
    store = shared_kv()
    await store.put(
        f"{RECONCILE_REQUEST_PREFIX}{definition_id}",
        uuid.uuid4().hex,
    )
    spawned_call_id: str | None = None
    while True:
        if await _reconciler_live(store):
            return spawned_call_id
        claim = _stamp()
        inserted = await store.put_if_absent(RECONCILE_START_KEY, claim)
        if not inserted.created:
            if inserted.value is None:
                # ModalKeyValueStore.put_if_absent reads after a failed insert; the
                # blocking claim was already released, so retry without deleting.
                continue
            if _younger_than(
                inserted.value, RECONCILE_CLAIM_SECONDS
            ) or not await _delete_claim(store, inserted.value):
                return spawned_call_id
            continue
        try:
            # Another caller may have spawned and released between the read above and the claim.
            if not await _reconciler_live(store):
                now = time.time()
                last_started = await store.get(RECONCILE_STARTED_AT_KEY)
                delay = max(
                    0.0,
                    RECONCILE_DEBOUNCE_SECONDS
                    - (
                        now - float(last_started)
                        if isinstance(last_started, (int, float))
                        else RECONCILE_DEBOUNCE_SECONDS
                    ),
                )
                spawned_call_id = await spawn(delay)
                await store.put(RECONCILE_CALL_KEY, spawned_call_id)
                await store.put(RECONCILE_STARTED_AT_KEY, now + delay)
        finally:
            await _delete_claim(store, claim)
        # Any caller that backed off while we held the claim expects a live reconciler
        # to see its request; if none is live after we release, re-enter for pending work.
        if not await _reconciler_live(store) and await pending_reconciliations():
            continue
        return spawned_call_id


async def pending_reconciliations() -> dict[str, str]:
    items = await shared_kv().list_items(
        RECONCILE_REQUEST_PREFIX,
        RECONCILE_COMPLETE_PREFIX,
    )
    requested = {
        key.removeprefix(RECONCILE_REQUEST_PREFIX): str(value)
        for key, value in items
        if key.startswith(RECONCILE_REQUEST_PREFIX)
    }
    completed = {
        key.removeprefix(RECONCILE_COMPLETE_PREFIX): str(value)
        for key, value in items
        if key.startswith(RECONCILE_COMPLETE_PREFIX)
    }
    return {
        definition_id: token
        for definition_id, token in requested.items()
        if completed.get(definition_id) != token
    }


async def complete_reconcile(definition_id: str, token: str) -> None:
    await shared_kv().put(
        f"{RECONCILE_COMPLETE_PREFIX}{definition_id}",
        token,
    )


async def release_reconcile_call(call_id: str) -> None:
    store = shared_kv()
    if await store.get(RECONCILE_CALL_KEY) == call_id:
        await store.delete(RECONCILE_CALL_KEY)


async def list_trainer_plans() -> tuple[TrainerPlanRecord, ...]:
    return tuple(
        TrainerPlanRecord.model_validate(value)
        for _, value in await shared_kv().list_items(TRAINER_PLAN_PREFIX)
    )


async def reconcile_trainers(
    kv: KeyValueStore,
    engines: EnginePlatform,
    definition_id: str,
    *,
    revision: str | None,
    maximum_instances: int | None,
    models_per_instance: int = 1,
    scale_up: bool = True,
    clock: Callable[[], float] = time.time,
) -> TrainerPlanRecord:
    def current_revision(instance: EngineInstance) -> bool:
        return revision is None or instance.revision == revision

    items = await kv.list_items(
        "model:",
        "placement:",
        "session_closed:",
        "trainer_demand:",
    )
    instances = await engines.list_instances()
    closed = {
        SessionClosedRecord.model_validate(value).session_id
        for key, value in items
        if key.startswith("session_closed:")
    }
    models = [
        ModelRecord.model_validate(value)
        for key, value in items
        if key.startswith("model:")
        and value["engine_definition_id"] == definition_id
        and value["session_id"] not in closed
    ]
    placements = {
        record.model_id: record
        for key, value in items
        if key.startswith("placement:")
        for record in (PlacementRecord.model_validate(value),)
    }
    demand_ids = {
        str(value["model_id"])
        for key, value in items
        if key.startswith("trainer_demand:")
        and isinstance(value, dict)
        and value.get("definition_id") == definition_id
        and isinstance(value.get("model_id"), str)
    } | set(placements)
    records = [
        instance
        for instance in instances
        if instance.definition_id == definition_id and not instance.terminal
    ]
    # Cancel queued/booting trainers from older revisions before counting capacity.
    stale_starting_records = [
        record
        for record in records
        if not current_revision(record) and record.state == "starting"
    ]
    if stale_starting_records:
        for record in stale_starting_records:
            live = await engines.get_instance(record.instance_id)
            if live is not None and live.state == "starting":
                await engines.stop_instance(record.instance_id)
        records = [
            instance
            for instance in await engines.list_instances()
            if instance.definition_id == definition_id and not instance.terminal
        ]
    current_ids = {record.instance_id for record in records if current_revision(record)}
    demanded_models = [model for model in models if model.model_id in demand_ids]
    live_models = [
        model
        for model in demanded_models
        if (
            model.model_id not in placements
            or placements[model.model_id].engine_instance_id in current_ids
        )
    ]
    desired = math.ceil(len(live_models) / models_per_instance)
    if maximum_instances is not None:
        desired = min(desired, maximum_instances)
    current = [record for record in records if current_revision(record)]
    usable = [record for record in current if record.state in {"starting", "running"}]
    if scale_up:
        missing = max(0, desired - len(usable))
        if (
            missing
            and maximum_instances is not None
            and len(records) >= maximum_instances
        ):
            stale = [
                record
                for record in records
                if not current_revision(record)
                and record.state in {"running", "draining"}
            ]
            await _stop_empty(
                engines,
                stale,
                len(records) - maximum_instances + missing,
            )
            records = [
                instance
                for instance in await engines.list_instances()
                if instance.definition_id == definition_id and not instance.terminal
            ]
        available = (
            missing
            if maximum_instances is None
            else max(0, maximum_instances - len(records))
        )
        for _ in range(min(max(0, desired - len(usable)), available)):
            instance = await engines.spawn_instance(definition_id)
            usable.append(instance)
    records = [
        instance
        for instance in await engines.list_instances()
        if instance.definition_id == definition_id and not instance.terminal
    ]
    current = [record for record in records if current_revision(record)]
    running = sorted(
        (record for record in current if record.state == "running"),
        key=lambda record: record.instance_id,
    )
    await _stop_empty(engines, running, max(0, len(current) - desired))
    for record in records:
        if not current_revision(record) and record.state == "running":
            await engines.set_instance_state(record.instance_id, "draining")
    draining = [
        instance
        for instance in await engines.list_instances()
        if instance.definition_id == definition_id and instance.state == "draining"
    ]
    await _stop_empty(engines, draining, len(draining))
    final = [
        instance
        for instance in await engines.list_instances()
        if instance.definition_id == definition_id and not instance.terminal
    ]
    current_final = [record for record in final if current_revision(record)]
    active = sum(record.state == "running" for record in current_final)
    starting = sum(record.state == "starting" for record in current_final)
    draining_count = sum(record.state == "draining" for record in final)
    stale_starting = any(
        record.state == "starting" and not current_revision(record) for record in final
    )
    plan = TrainerPlanRecord(
        definition_id=definition_id,
        observed_at=clock(),
        live_models=len(demanded_models),
        desired_instances=desired,
        maximum_instances=maximum_instances,
        active_instances=active,
        starting_instances=starting,
        draining_instances=draining_count,
        pending_models=(
            0
            if maximum_instances is None
            else max(
                0,
                len(live_models) - maximum_instances * models_per_instance,
            )
        ),
        converged=(
            active + starting == desired and draining_count == 0 and not stale_starting
        ),
        updated_at=clock(),
    )
    await kv.put(trainer_plan_key(definition_id), plan.model_dump(mode="json"))
    return plan


async def _model_ids(
    engines: EnginePlatform,
    records: list[EngineInstance],
) -> dict[str, tuple[str, ...]]:
    result = {}
    for record in records:
        try:
            result[record.instance_id] = await engines.client(
                record.instance_id
            ).model_ids()
        except Exception:
            _log.exception("list models on %s", record.instance_id)
    return result


async def _stop_empty(
    engines: EnginePlatform,
    records: list[EngineInstance],
    limit: int,
) -> None:
    infos = await _model_ids(engines, records)
    stopped = 0
    for record in records:
        if stopped >= limit or infos.get(record.instance_id) != ():
            continue
        try:
            acknowledged = await engines.client(record.instance_id).shutdown_if_idle()
        except Exception:
            _log.exception("shutdown %s", record.instance_id)
            continue
        if not acknowledged:
            continue
        await engines.stop_instance(record.instance_id)
        stopped += 1


TRANSIENT_POLL_ERRORS = (
    modal.exception.AuthError,
    modal.exception.ConnectionError,
    modal.exception.InternalError,
    modal.exception.ResourceExhaustedError,
    modal.exception.ServiceError,
    OSError,
)


async def _call_finished(call_id: str) -> bool:
    try:
        await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
    except TimeoutError:
        return False
    except TRANSIENT_POLL_ERRORS:
        _log.exception("trainer reconcile liveness poll %s", call_id)
        return False
    except Exception:
        return True
    return True
