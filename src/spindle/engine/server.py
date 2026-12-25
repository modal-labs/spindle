from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import zstandard
from tinker.types.forward_backward_input import ForwardBackwardInput

from spindle.encoding import fingerprint
from spindle.errors import (
    EngineSaturated,
    RecordNotFound,
    RequestRejected,
    SequenceConflict,
    TrainerOutOfMemory,
)
from spindle.request_timing import mark
from spindle.stability import (
    ALL_CAPTURES,
    CaptureStore,
    fetch_and_assemble_payload,
    payload_sequence_ids,
)
from spindle.usage import ContainerUsage
from spindle.usage.meter import WINDOW_S

from .api import (
    BATCHED_OPERATIONS,
    Command,
    Executor,
    FutureState,
    FutureStatus,
    OperationKind,
)
from .ingress import decode_forward_backward, decode_json_operation
from .operations import (
    LoadCheckpointPayload,
    OperationPayload,
    SaveWeightsForSamplerPayload,
    SkipPayload,
    serialize_operation_payload,
)
from .training_transport import encode_payload

SLOW_CAPTURE_FETCH_S = 60.0
PERSISTED_OPERATIONS = {
    OperationKind.SAVE_WEIGHTS,
    OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
}
# Quick operations that send a client back to sampling. They run ahead of other queued work.
# Saves only take a snapshot here; writing it out happens in the background.
SHORT_OPERATIONS = {
    OperationKind.OPTIM_STEP,
    OperationKind.SAVE_WEIGHTS,
    OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
}
PERSIST_LANES = {
    OperationKind.SAVE_WEIGHTS: "checkpoint",
    OperationKind.SAVE_WEIGHTS_FOR_SAMPLER: "sampler",
}


class Observer(Protocol):
    def register_model(self, model_id: str, spec: object) -> None: ...
    def forget_model(self, model_id: str) -> None: ...
    def begin(self, operation: Operation) -> None: ...
    def reuse(self, request_id: str) -> None: ...
    def finish(self, operation: Operation, state: FutureState) -> None: ...
    def set_activity(self, lane: str, operation: str) -> None: ...

    def span(
        self,
        model: str | tuple[str, ...] | list[str],
        name: str,
        lane: str,
        t0: float,
        t1: float | None = None,
        **attrs,
    ) -> None: ...

    def state(
        self,
        model: str | tuple[str, ...] | list[str],
        state: str,
        **detail,
    ) -> None: ...


def _failure(exc: BaseException, what: str) -> str:
    logging.getLogger(__name__).error("engine %s failed", what, exc_info=exc)
    return f"{type(exc).__name__}: {exc}"


def _has_checkpoint(spec: object) -> bool:
    return isinstance(spec, Mapping) and isinstance(spec.get("checkpoint"), Mapping)


@dataclass(frozen=True)
class Operation:
    request_id: str
    model_id: str
    seq_id: int
    kind: OperationKind
    payload: OperationPayload
    encoded_payload: bytes | None = field(default=None, compare=False, repr=False)
    queued_at: float = field(default_factory=time.monotonic, compare=False, repr=False)
    capture_error: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class _PersistJob:
    operation: Operation
    capture: object


@dataclass(frozen=True)
class _AcceptOperation:
    model_id: str
    spec: object
    done: asyncio.Future[bool]


@dataclass(frozen=True)
class _UnloadOperation:
    model_id: str
    done: asyncio.Future[None]


@dataclass
class _ModelState:
    spec: object
    session_id: str | None = None
    next_seq: int = 1
    buffered: dict[int, Operation] = field(default_factory=dict)
    capture_pending: dict[int, asyncio.Task[None]] = field(default_factory=dict)
    fingerprints: dict[int, str] = field(default_factory=dict)
    done: deque[int] = field(default_factory=deque)
    retrieved: set[int] = field(default_factory=set)
    completed_at: dict[int, float] = field(default_factory=dict)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    registration: asyncio.Future[bool] | None = None
    unload: asyncio.Future[None] | None = None


class Engine:
    """Schedule model operations and track their asynchronous results."""

    def __init__(
        self,
        executor: Executor,
        *,
        max_models: int = 8,
        max_buffered: int = 256,
        max_results: int = 1024,
        result_retention_s: float = 900.0,
        observer: Observer | None = None,
        checkpoint_persistence_concurrency: int = 1,
        sampler_persistence_concurrency: int = 1,
        max_forward_backward_batch: int | None = None,
        max_forward_backward_models: int | None = None,
        usage: ContainerUsage | None = None,
        capture_store: CaptureStore | None = None,
        supported_captures: frozenset[str] = ALL_CAPTURES,
        auto_apply_mask: bool = True,
        max_capture_concurrency: int = 16,
        capture_fetch_timeout_s: float = 600.0,
        on_sampler_saved: Callable[[str, int], None] | None = None,
    ) -> None:
        if checkpoint_persistence_concurrency < 1:
            raise ValueError("checkpoint_persistence_concurrency must be positive")
        if sampler_persistence_concurrency < 1:
            raise ValueError("sampler_persistence_concurrency must be positive")
        if result_retention_s < 0:
            raise ValueError("result_retention_s must not be negative")
        if max_forward_backward_batch is not None and max_forward_backward_batch < 1:
            raise ValueError("max_forward_backward_batch must be positive")
        if max_forward_backward_models is not None and max_forward_backward_models < 1:
            raise ValueError("max_forward_backward_models must be positive")
        if max_capture_concurrency < 1:
            raise ValueError("max_capture_concurrency must be positive")
        if capture_fetch_timeout_s <= 0:
            raise ValueError("capture_fetch_timeout_s must be positive")
        self.executor = executor
        self.observer = observer
        self.usage = usage
        self.on_sampler_saved = on_sampler_saved
        self.capture_store = capture_store
        self.supported_captures = frozenset(supported_captures)
        self.auto_apply_mask = auto_apply_mask
        self._capture_sem = asyncio.Semaphore(max_capture_concurrency)
        self.capture_fetch_timeout_s = capture_fetch_timeout_s
        self._persistence_active: dict[str, int] = {}
        self.max_models = max_models
        self.max_buffered = max_buffered
        self.max_results = max_results
        self.result_retention_s = result_retention_s
        self.checkpoint_persistence_concurrency = checkpoint_persistence_concurrency
        self.sampler_persistence_concurrency = sampler_persistence_concurrency
        self.max_forward_backward_batch = max_forward_backward_batch
        self.max_forward_backward_models = max_forward_backward_models
        self._checkpoint_inflight: set[str] = set()
        self._sampler_inflight: set[str] = set()
        self.draining = False
        self._models: dict[str, _ModelState] = {}
        self._futures: dict[str, FutureState] = {}
        self._lock = asyncio.Lock()
        self._work = asyncio.Condition(self._lock)
        self._completed = asyncio.Condition(self._lock)
        self._lifecycle: deque[_AcceptOperation | _UnloadOperation] = deque()
        self._checkpoint_persistence: asyncio.Queue[_PersistJob] = asyncio.Queue()
        self._sampler_persistence: asyncio.Queue[_PersistJob] = asyncio.Queue()
        self._tasks: tuple[asyncio.Task[None], ...] = ()
        self._closing = False

    async def accept_model(self, model_id: str, spec: object) -> bool:
        async with self._lock:
            model = self._models.get(model_id)
            registering = model is None
            if registering:
                if self.draining or len(self._models) >= self.max_models:
                    return False
                if self.observer is not None:
                    self.observer.register_model(model_id, spec)
                registration = asyncio.get_running_loop().create_future()
                raw_session_id = (
                    spec.get("session_id") if isinstance(spec, Mapping) else None
                )
                session_id = (
                    raw_session_id
                    if isinstance(raw_session_id, str) and raw_session_id
                    else None
                )
                model = self._models[model_id] = _ModelState(
                    spec=spec,
                    session_id=session_id,
                    registration=registration,
                )
                self._lifecycle.append(_AcceptOperation(model_id, spec, registration))
                self._start_tasks()
                self._work.notify_all()
            elif model.unload is not None:
                return False
            else:
                registration = model.registration
        return await asyncio.shield(registration)  # ty: ignore[invalid-argument-type]

    async def model_ids(self) -> tuple[str, ...]:
        async with self._lock:
            return tuple(self._models)

    @property
    def loaded(self) -> tuple[str, ...]:
        return tuple(self._models)

    async def forward_backward(
        self, body: bytes, content_type: str, content_encoding: str = "identity"
    ) -> str:
        mark("engine.forward_backward.received", bytes=len(body))
        if content_encoding == "zstd":
            body = await asyncio.to_thread(
                zstandard.ZstdDecompressor().decompress, body
            )
        model_id, seq_id, kind, payload = await asyncio.to_thread(
            decode_forward_backward, body, content_type
        )
        mark("engine.forward_backward.decoded", request_id=f"{model_id}:{seq_id}")
        return await self._submit(kind, model_id, seq_id, payload)

    async def forward(self, request: dict) -> str:
        model_id, seq_id, payload = decode_json_operation(
            OperationKind.FORWARD,
            request,
        )
        return await self._submit(OperationKind.FORWARD, model_id, seq_id, payload)

    async def optim_step(self, request: dict) -> str:
        model_id, seq_id, payload = decode_json_operation(
            OperationKind.OPTIM_STEP,
            request,
        )
        return await self._submit(OperationKind.OPTIM_STEP, model_id, seq_id, payload)

    async def save_weights(self, request: dict) -> str:
        model_id, seq_id, payload = decode_json_operation(
            OperationKind.SAVE_WEIGHTS,
            request,
        )
        return await self._submit(OperationKind.SAVE_WEIGHTS, model_id, seq_id, payload)

    async def load_weights(self, request: dict) -> str:
        model_id, seq_id, payload = decode_json_operation(
            OperationKind.LOAD_WEIGHTS,
            request,
        )
        return await self._submit(OperationKind.LOAD_WEIGHTS, model_id, seq_id, payload)

    async def save_weights_for_sampler(self, request: dict) -> str:
        model_id, seq_id, payload = decode_json_operation(
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
            request,
        )
        return await self._submit(
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
            model_id,
            seq_id,
            payload,
        )

    async def skip_sequence(self, model_id: str, seq_id: int, error: str) -> str:
        return await self._submit(
            OperationKind.SKIP,
            model_id,
            seq_id,
            SkipPayload(error=error),
        )

    async def retrieve_future(
        self,
        request_id: str,
        timeout: float = 0.0,
    ) -> FutureState | None:
        deadline = asyncio.get_running_loop().time() + timeout
        async with self._lock:
            while True:
                state = self._futures.get(request_id)
                remaining = deadline - asyncio.get_running_loop().time()
                if (
                    state is None
                    or state.status != FutureStatus.PENDING
                    or remaining <= 0
                ):
                    self._mark_retrieved(request_id, state)
                    return state
                try:
                    await asyncio.wait_for(self._completed.wait(), remaining)
                except TimeoutError:
                    state = self._futures.get(request_id)
                    self._mark_retrieved(request_id, state)
                    return state

    def _mark_retrieved(self, request_id: str, state: FutureState | None) -> None:
        if state is None or state.status == FutureStatus.PENDING:
            return
        mark(
            "engine.retrieve.returned",
            request_id=request_id,
            status=state.status.value,
        )
        model_id, _, seq = request_id.rpartition(":")
        model = self._models.get(model_id)
        if model is None:
            return
        try:
            model.retrieved.add(int(seq))
        except ValueError:
            return
        self._evict_retrieved(model_id, model)

    async def shutdown_if_idle(self) -> bool:
        async with self._lock:
            if self._models:
                return False
            self.draining = True
            return True

    async def unload_model(self, model_id: str) -> None:
        while True:
            async with self._lock:
                if self._closing:
                    return
                model = self._models.get(model_id)
                if model is None:
                    return
                if not model.ready.is_set():
                    ready = model.ready
                    done = None
                else:
                    ready = None
                    done = model.unload
                    if done is None:
                        done = asyncio.get_running_loop().create_future()
                        model.unload = done
                        if self.observer is not None:
                            for pending in model.buffered.values():
                                self.observer.finish(
                                    pending, FutureState(FutureStatus.FAILED)
                                )
                        for task in model.capture_pending.values():
                            task.cancel()
                        model.capture_pending.clear()
                        model.buffered.clear()
                        for seq_id in model.fingerprints:
                            self._futures.pop(f"{model_id}:{seq_id}", None)
                        model.retrieved.clear()
                        self._lifecycle.append(_UnloadOperation(model_id, done))
                        self._start_tasks()
                        self._work.notify_all()
                        self._completed.notify_all()
            if ready is None:
                await asyncio.shield(done)  # ty: ignore[invalid-argument-type]
                return
            await ready.wait()

    async def close(self) -> None:
        capture_tasks: list[asyncio.Task[None]] = []
        async with self._lock:
            if self._closing:
                return
            self._closing = True
            self.draining = True
            tasks, self._tasks = self._tasks, ()
            for model in self._models.values():
                for task in model.capture_pending.values():
                    task.cancel()
                    capture_tasks.append(task)
                model.capture_pending.clear()
            self._work.notify_all()
        if capture_tasks:
            await asyncio.gather(*capture_tasks, return_exceptions=True)
        if tasks:
            command_task, *persistence_tasks = tasks
            await asyncio.gather(command_task, return_exceptions=True)
            await self._join_persistence()
            for task in persistence_tasks:
                task.cancel()
            await asyncio.gather(
                *persistence_tasks,
                return_exceptions=True,
            )
        for model in self._models.values():
            if model.registration is not None and not model.registration.done():
                model.registration.cancel()
            if model.unload is not None and not model.unload.done():
                model.unload.cancel()

    async def _submit(
        self,
        kind: OperationKind,
        model_id: str,
        seq_id: int,
        payload: OperationPayload,
    ) -> str:
        fingerprint_started = time.perf_counter()
        needs_capture = isinstance(payload, ForwardBackwardInput) and bool(
            payload_sequence_ids(payload)
        )
        if needs_capture and self.capture_store is None:
            raise ValueError(
                "stability info capture store is not configured on this trainer"
            )

        def prepare():
            if isinstance(payload, ForwardBackwardInput) and not needs_capture:
                encoded = encode_payload(payload)
                digest = hashlib.sha256()
                digest.update(kind.value.encode() + b"\0")
                digest.update(encoded)
                return encoded, digest.hexdigest()
            return None, fingerprint(kind.value, serialize_operation_payload(payload))

        encoded_payload, mark_ = await asyncio.to_thread(prepare)
        fingerprint_s = time.perf_counter() - fingerprint_started
        operation = Operation(
            request_id=f"{model_id}:{seq_id}",
            model_id=model_id,
            seq_id=seq_id,
            kind=kind,
            payload=payload,
            encoded_payload=encoded_payload,
        )
        async with self._lock:
            model = self._models.get(operation.model_id)
            if model is None or model.unload is not None:
                raise RecordNotFound("model", operation.model_id)
            seen = model.fingerprints.get(operation.seq_id)
            if seen is not None:
                if seen != mark_:
                    raise SequenceConflict(operation.model_id, operation.seq_id)
                if self.observer is not None:
                    self.observer.reuse(operation.request_id)
                return operation.request_id
            if operation.seq_id < model.next_seq:
                raise SequenceConflict(operation.model_id, operation.seq_id)
            if self.draining:
                raise EngineSaturated("draining")
            if len(model.buffered) >= self.max_buffered:
                raise EngineSaturated("operation buffer full")
            if self.observer is not None:
                self.observer.begin(operation)
            model.fingerprints[operation.seq_id] = mark_
            model.buffered[operation.seq_id] = operation
            self._futures[operation.request_id] = FutureState(FutureStatus.PENDING)
            if needs_capture:
                model.capture_pending[operation.seq_id] = asyncio.create_task(
                    self._fetch_captures(operation, model.session_id)
                )
            self._start_tasks()
            if not needs_capture:
                self._work.notify_all()
        mark(
            "engine.op.submitted",
            request_id=operation.request_id,
            kind=operation.kind.value,
            fingerprint_s=fingerprint_s,
        )
        return operation.request_id

    async def _fetch_captures(
        self, operation: Operation, session_id: str | None
    ) -> None:
        assert self.capture_store is not None
        assert isinstance(operation.payload, ForwardBackwardInput)
        current = asyncio.current_task()
        try:
            async with (
                self._capture_sem,
                asyncio.timeout(self.capture_fetch_timeout_s),
            ):
                started = time.monotonic()
                enriched = await fetch_and_assemble_payload(
                    operation.payload,
                    store=self.capture_store,
                    session_id=session_id,
                    supported_captures=self.supported_captures,
                    auto_apply_mask=self.auto_apply_mask,
                )
            elapsed = time.monotonic() - started
            if elapsed > SLOW_CAPTURE_FETCH_S:
                logging.getLogger(__name__).warning(
                    "capture fetch for %s took %.0fs (%d sequences)",
                    operation.request_id,
                    elapsed,
                    len(payload_sequence_ids(operation.payload)),
                )
            encoded = await asyncio.to_thread(encode_payload, enriched)
            resolved = Operation(
                request_id=operation.request_id,
                model_id=operation.model_id,
                seq_id=operation.seq_id,
                kind=operation.kind,
                payload=enriched,
                encoded_payload=encoded,
                queued_at=operation.queued_at,
            )
        except asyncio.CancelledError:
            async with self._lock:
                model = self._models.get(operation.model_id)
                if (
                    model is not None
                    and model.capture_pending.get(operation.seq_id) is current
                ):
                    model.capture_pending.pop(operation.seq_id, None)
            raise
        except Exception as exc:  # noqa: BLE001
            resolved = Operation(
                request_id=operation.request_id,
                model_id=operation.model_id,
                seq_id=operation.seq_id,
                kind=operation.kind,
                payload=operation.payload,
                encoded_payload=None,
                queued_at=operation.queued_at,
                capture_error=_failure(exc, f"capture_fetch:{operation.request_id}"),
            )
        async with self._lock:
            model = self._models.get(operation.model_id)
            if model is None:
                return
            if model.capture_pending.get(operation.seq_id) is current:
                model.capture_pending.pop(operation.seq_id, None)
            if model.buffered.get(operation.seq_id) is operation:
                model.buffered[operation.seq_id] = resolved
                self._work.notify_all()

    def _start_tasks(self) -> None:
        if self._tasks or self._closing:
            return
        self._tasks = (
            asyncio.create_task(self._run_loop()),
            *(
                asyncio.create_task(
                    self._persistence_loop(self._checkpoint_persistence)
                )
                for _ in range(self.checkpoint_persistence_concurrency)
            ),
            *(
                asyncio.create_task(self._persistence_loop(self._sampler_persistence))
                for _ in range(self.sampler_persistence_concurrency)
            ),
        )

    def _observe_state(self, models: tuple[str, ...] | list[str], state: str) -> None:
        if self.observer is not None:
            self.observer.state(tuple(models), state)

    def _observe_span(
        self,
        models: tuple[str, ...] | list[str],
        name: str,
        lane: str,
        started: float,
        **attrs,
    ) -> None:
        if self.observer is not None and models:
            self.observer.span(tuple(models), name, lane, started, time.time(), **attrs)

    async def _run_loop(self) -> None:
        busy = False
        working_since: float | None = None
        while True:
            async with self._lock:
                waiting_since = time.monotonic()
                if working_since is not None and self.usage is not None:
                    self.usage.busy(waiting_since - working_since)
                if busy and (self._closing or self._ready_batch() is None):
                    self._observe_state(tuple(self._models), "idle")
                    busy = False
                while not self._closing and (operations := self._ready_batch()) is None:
                    try:
                        await asyncio.wait_for(
                            self._work.wait(),
                            None if self.usage is None else WINDOW_S,
                        )
                    except TimeoutError:
                        now = time.monotonic()
                        if self.usage is not None:
                            self.usage.idle(now - waiting_since)
                        waiting_since = now
                if self.usage is not None:
                    self.usage.idle(time.monotonic() - waiting_since)
                if self._closing:
                    return
                self._consume_ready(operations)  # ty: ignore[invalid-argument-type]
            busy = True
            working_since = time.monotonic()
            operation = operations[0]
            if isinstance(operation, _AcceptOperation):
                await self._run_accept(operation)
                continue
            if isinstance(operation, _UnloadOperation):
                await self._run_unload(operation)
                continue
            if operation.kind == OperationKind.SKIP:
                assert isinstance(operation.payload, SkipPayload)
                async with self._lock:
                    self._finish(
                        operation,
                        FutureState(FutureStatus.FAILED, error=operation.payload.error),
                    )
                continue
            if operation.capture_error is not None:
                async with self._lock:
                    self._finish(
                        operation,
                        FutureState(FutureStatus.FAILED, error=operation.capture_error),
                    )
                continue
            if operation.kind in PERSISTED_OPERATIONS:
                await self._capture_for_persistence(operation)
                continue
            models = tuple(dict.fromkeys(item.model_id for item in operations))
            self._observe_state(models, f"executing:{operation.kind.value}")
            mark(
                "engine.op.exec_begin",
                kind=operation.kind.value,
                request_ids=[item.request_id for item in operations],
            )
            started = time.time()
            try:
                if operation.kind in BATCHED_OPERATIONS:
                    results = await self._execute_batch(operations)  # ty: ignore[invalid-argument-type]
                else:
                    results = (
                        await self.executor.execute(
                            operation.model_id,
                            operation.kind,
                            operation.payload,
                        ),
                    )
                states = tuple(
                    FutureState(FutureStatus.COMPLETE, result=result)
                    for result in results
                )
                mark(
                    "engine.op.exec_end",
                    kind=operation.kind.value,
                    request_ids=[item.request_id for item in operations],
                    ok=True,
                )
            except Exception as exc:  # noqa: BLE001
                error = _failure(exc, f"{operation.kind.value} x{len(operations)}")  # ty: ignore[invalid-argument-type]
                if len(operations) > 1 and (  # ty: ignore[invalid-argument-type]
                    operation.kind == OperationKind.FORWARD
                    or isinstance(exc, (TrainerOutOfMemory, RequestRejected))
                ):
                    # Forwards, rejected requests and passes skipped after running out of memory
                    # change no state: retry alone so one client's request doesn't fail the others.
                    states = tuple(
                        [await self._execute_alone(item) for item in operations]  # ty: ignore[invalid-argument-type]
                    )
                else:
                    states = tuple(
                        FutureState(FutureStatus.FAILED, error=error)
                        for _ in operations
                    )
                mark(
                    "engine.op.exec_end",
                    kind=operation.kind.value,
                    request_ids=[item.request_id for item in operations],
                    ok=False,
                )
            self._observe_span(
                models,
                operation.kind.value,
                "gpu",
                started,
                seq_ids=[item.seq_id for item in operations],
                n=len(operations),  # ty: ignore[invalid-argument-type]
                ok=all(state.status == FutureStatus.COMPLETE for state in states),
            )
            async with self._lock:
                for item, state in zip(operations, states, strict=True):  # ty: ignore[invalid-argument-type]
                    self._finish(item, state)  # ty: ignore[invalid-argument-type]
            mark(
                "engine.op.finished",
                kind=operation.kind.value,
                request_ids=[item.request_id for item in operations],
            )

    async def _execute_batch(self, operations: tuple[Operation, ...]) -> tuple:
        results = await self.executor.execute_forward_backward_batch(
            tuple(
                Command(item.model_id, item.kind, item.payload, item.encoded_payload)
                for item in operations
            )
        )
        if len(results) != len(operations):
            raise RuntimeError("executor returned the wrong result count")
        return results

    async def _execute_alone(self, operation: Operation) -> FutureState:
        try:
            (result,) = await self._execute_batch((operation,))
        except Exception as exc:  # noqa: BLE001
            return FutureState(
                FutureStatus.FAILED, error=_failure(exc, operation.kind.value)
            )
        return FutureState(FutureStatus.COMPLETE, result=result)

    async def _run_accept(self, operation: _AcceptOperation) -> None:
        error = None
        started = time.time()
        self._observe_state((operation.model_id,), "executing:accept")
        try:
            await self.executor.accept_model(operation.model_id, operation.spec)
            if isinstance(operation.spec, Mapping):
                checkpoint = operation.spec.get("checkpoint")
                if isinstance(checkpoint, Mapping):
                    await self.executor.execute(
                        operation.model_id,
                        OperationKind.LOAD_WEIGHTS,
                        LoadCheckpointPayload.model_validate(checkpoint),
                    )
        except Exception as exc:
            error = ValueError(f"accept model: {exc}")
            logging.getLogger(__name__).exception("executor accept_model")
            try:
                await self.executor.unload_model(operation.model_id)
            except Exception:
                logging.getLogger(__name__).exception("executor unload_model")
        self._observe_span(
            (operation.model_id,),
            "accept",
            "gpu",
            started,
            ok=error is None,
        )
        async with self._lock:
            model = self._models.get(operation.model_id)
            if model is not None and model.registration is operation.done:
                if error is not None:
                    self._models.pop(operation.model_id)
                model.ready.set()
        if not operation.done.done():
            if error is None:
                operation.done.set_result(True)
            else:
                operation.done.set_exception(error)

    async def _run_unload(self, operation: _UnloadOperation) -> None:
        error = None
        started = time.time()
        self._observe_state((operation.model_id,), "executing:unload")
        try:
            await self.executor.unload_model(operation.model_id)
        except Exception as exc:  # noqa: BLE001
            error = exc
        self._observe_span(
            (operation.model_id,), "unload", "gpu", started, ok=error is None
        )
        if self.observer is not None:
            self.observer.forget_model(operation.model_id)
        async with self._lock:
            model = self._models.get(operation.model_id)
            if model is not None and model.unload is operation.done:
                self._models.pop(operation.model_id)
        if operation.done.done():
            return
        if error is None:
            operation.done.set_result(None)
        else:
            operation.done.set_exception(error)

    async def _capture_for_persistence(self, operation: Operation) -> None:
        is_checkpoint = operation.kind == OperationKind.SAVE_WEIGHTS
        queue = (
            self._checkpoint_persistence if is_checkpoint else self._sampler_persistence
        )
        # Reservation covers capture and persistence; eligibility is checked
        # before consuming the operation so backpressure cannot stall dispatch.
        async with self._lock:
            if is_checkpoint:
                self._checkpoint_inflight.add(operation.model_id)
            else:
                self._sampler_inflight.add(operation.model_id)
        name = f"capture:{operation.kind.value}"
        self._observe_state((operation.model_id,), f"executing:{name}")
        started = time.time()
        try:
            capture = await self.executor.capture_snapshot(
                operation.model_id,
                operation.kind,
                operation.payload,
            )
        except Exception as exc:  # noqa: BLE001
            self._observe_span(
                (operation.model_id,),
                name,
                "gpu",
                started,
                seq_ids=[operation.seq_id],
                ok=False,
            )
            async with self._lock:
                if is_checkpoint:
                    self._checkpoint_inflight.discard(operation.model_id)
                else:
                    self._sampler_inflight.discard(operation.model_id)
                self._work.notify_all()
                self._finish(
                    operation,
                    FutureState(FutureStatus.FAILED, error=_failure(exc, name)),
                )
            return
        self._observe_span(
            (operation.model_id,),
            name,
            "gpu",
            started,
            seq_ids=[operation.seq_id],
            ok=True,
        )
        await queue.put(_PersistJob(operation, capture))

    async def _persistence_loop(self, queue: asyncio.Queue[_PersistJob]) -> None:
        while True:
            job = await queue.get()
            started = time.time()
            lane = PERSIST_LANES[job.operation.kind]
            self._persistence_active[lane] = self._persistence_active.get(lane, 0) + 1
            if self.observer is not None and self._persistence_active[lane] == 1:
                self.observer.set_activity(lane, job.operation.kind.value)
            try:
                try:
                    result = await self.executor.persist_snapshot(
                        job.operation.model_id,
                        job.operation.kind,
                        job.operation.payload,
                        job.capture,
                    )
                    state = FutureState(FutureStatus.COMPLETE, result=result)
                    self._report_saved_sampler(job.operation)
                except Exception as exc:  # noqa: BLE001
                    state = FutureState(
                        FutureStatus.FAILED,
                        error=_failure(exc, f"persist:{job.operation.kind.value}"),
                    )
                self._observe_span(
                    (job.operation.model_id,),
                    f"persist:{job.operation.kind.value}",
                    PERSIST_LANES[job.operation.kind],
                    started,
                    seq_ids=[job.operation.seq_id],
                    ok=state.status == FutureStatus.COMPLETE,
                )
                async with self._lock:
                    self._finish(job.operation, state)
                    if queue is self._checkpoint_persistence:
                        self._checkpoint_inflight.discard(job.operation.model_id)
                    else:
                        self._sampler_inflight.discard(job.operation.model_id)
                    self._work.notify_all()
            finally:
                self._persistence_active[lane] -= 1
                if self.observer is not None and self._persistence_active[lane] == 0:
                    self.observer.set_activity(lane, "idle")
                queue.task_done()

    def _report_saved_sampler(self, operation: Operation) -> None:
        payload = operation.payload
        if self.on_sampler_saved is None or not isinstance(
            payload, SaveWeightsForSamplerPayload
        ):
            return
        try:
            self.on_sampler_saved(operation.model_id, payload.publish_version)
        except Exception:
            logging.getLogger(__name__).exception(
                "Reporting saved sampler weights failed"
            )

    async def _join_persistence(self) -> None:
        await asyncio.gather(
            self._checkpoint_persistence.join(),
            self._sampler_persistence.join(),
        )

    def _finish(self, operation: Operation, state: FutureState) -> None:
        if self.observer is not None:
            self.observer.finish(operation, state)
        if (
            self.usage is not None
            and state.status == FutureStatus.COMPLETE
            and operation.kind
            in (OperationKind.FORWARD, OperationKind.FORWARD_BACKWARD)
        ):
            self.usage.trained(operation.model_id, operation.payload)
        model = self._models.get(operation.model_id)
        if model is not None and model.unload is None:
            self._futures[operation.request_id] = state
            model.done.append(operation.seq_id)
            model.completed_at[operation.seq_id] = time.monotonic()
            self._evict_retrieved(operation.model_id, model)
        self._completed.notify_all()

    def _evict_retrieved(self, model_id: str, model: _ModelState) -> None:
        now = time.monotonic()
        while len(model.done) > self.max_results:
            oldest = model.done[0]
            if oldest not in model.retrieved:
                break
            completed = model.completed_at.get(oldest)
            if completed is not None and now - completed < self.result_retention_s:
                break
            model.done.popleft()
            model.retrieved.discard(oldest)
            model.completed_at.pop(oldest, None)
            self._futures.pop(f"{model_id}:{oldest}", None)
            model.fingerprints.pop(oldest, None)

    def _ready_lifecycle(
        self,
    ) -> _AcceptOperation | _UnloadOperation | None:
        for operation in self._lifecycle:
            if isinstance(operation, _UnloadOperation):
                if (
                    operation.model_id in self._checkpoint_inflight
                    or operation.model_id in self._sampler_inflight
                ):
                    continue
                return operation
            if _has_checkpoint(operation.spec) and self._checkpoint_inflight:
                continue
            return operation
        return None

    def _ready_batch(
        self,
    ) -> tuple[Operation | _AcceptOperation | _UnloadOperation, ...] | None:
        lifecycle = self._ready_lifecycle()
        if lifecycle is not None:
            return (lifecycle,)
        load_waiting = any(
            isinstance(op, _AcceptOperation) and _has_checkpoint(op.spec)
            for op in self._lifecycle
        ) or any(
            model.ready.is_set()
            and model.unload is None
            and (op := model.buffered.get(model.next_seq)) is not None
            and op.kind == OperationKind.LOAD_WEIGHTS
            and op.model_id not in self._sampler_inflight
            for model in self._models.values()
        )
        ready = []
        for model in self._models.values():
            if not model.ready.is_set() or model.unload is not None:
                continue
            operation = model.buffered.get(model.next_seq)
            if operation is not None:
                if operation.seq_id in model.capture_pending:
                    continue
                if operation.kind == OperationKind.SAVE_WEIGHTS and (
                    load_waiting
                    or operation.model_id in self._checkpoint_inflight
                    or len(self._checkpoint_inflight)
                    >= self.checkpoint_persistence_concurrency
                ):
                    continue
                if operation.kind == OperationKind.SAVE_WEIGHTS_FOR_SAMPLER and (
                    operation.model_id in self._sampler_inflight
                    or len(self._sampler_inflight)
                    >= self.sampler_persistence_concurrency
                ):
                    continue
                if operation.kind == OperationKind.LOAD_WEIGHTS and (
                    self._checkpoint_inflight
                    or operation.model_id in self._sampler_inflight
                ):
                    continue
                ready.append(operation)
        if not ready:
            return None
        ready.sort(
            key=lambda operation: (
                operation.kind not in SHORT_OPERATIONS,
                operation.queued_at,
            )
        )

        selected = [ready[0]]
        if ready[0].capture_error is not None:
            return (ready[0],)
        if ready[0].kind in BATCHED_OPERATIONS:
            limit = self.max_forward_backward_batch
            models = self.max_forward_backward_models
            key = self._forward_backward_batch_key(ready[0])
            for operation in ready[1:]:
                if limit is not None and len(selected) >= limit:
                    break
                if models is not None and len(selected) >= models:
                    break
                if (
                    operation.capture_error is None
                    and operation.kind in BATCHED_OPERATIONS
                    and self._forward_backward_batch_key(operation) == key
                ):
                    selected.append(operation)
            for operation in tuple(selected):
                model_state = self._models[operation.model_id]
                buffered = model_state.buffered
                seq_id = operation.seq_id + 1
                while (
                    (limit is None or len(selected) < limit)
                    and seq_id not in model_state.capture_pending
                    and (queued := buffered.get(seq_id)) is not None
                    and queued.capture_error is None
                    and queued.kind in BATCHED_OPERATIONS
                    and self._forward_backward_batch_key(queued) == key
                ):
                    selected.append(queued)
                    seq_id += 1
        return tuple(selected)

    def _consume_ready(
        self,
        operations: tuple[Operation | _AcceptOperation | _UnloadOperation, ...],
    ) -> None:
        first = operations[0]
        if isinstance(first, _AcceptOperation | _UnloadOperation):
            try:
                self._lifecycle.remove(first)
            except ValueError as exc:
                raise RuntimeError(
                    "lifecycle operation changed before execution"
                ) from exc
            return
        for operation in operations:
            if not isinstance(operation, Operation):
                raise RuntimeError("operation batch contains lifecycle work")
            model = self._models[operation.model_id]
            queued = model.buffered.pop(model.next_seq)
            if queued is not operation:
                raise RuntimeError("model operation changed before execution")
            model.next_seq += 1

    @staticmethod
    def _forward_backward_batch_key(operation: Operation) -> str:
        payload = operation.payload
        if not isinstance(payload, ForwardBackwardInput):
            raise ValueError("forward_backward requires a forward payload")
        return fingerprint(
            operation.kind.value,
            {
                "loss_fn": payload.loss_fn,
                "loss_fn_config": payload.loss_fn_config,
                "router_replay": any(
                    "routed_experts" in datum.loss_fn_inputs for datum in payload.data
                ),
            },
        )
