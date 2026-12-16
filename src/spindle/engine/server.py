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
    SequenceConflict,
    TrainerOutOfMemory,
)
from spindle.proto.responses import merge_forward_backward_results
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
_MIN_VIRTUAL_TIME_STEP = 1e-6


def _datum_tokens(datum: object) -> int:
    model_input = getattr(datum, "model_input", None)
    chunks = getattr(model_input, "chunks", None) or ()
    return sum(
        len(tokens)
        if (tokens := getattr(chunk, "tokens", None)) is not None
        else getattr(chunk, "expected_tokens", None) or 0
        for chunk in chunks
    )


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
class _ChunkProgress:
    operation: Operation
    offset: int
    results: list[object] = field(default_factory=list)
    datum_counts: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class _ExecutionSlice:
    operation: Operation
    start: int
    end: int
    total_datums: int
    payload: ForwardBackwardInput
    encoded_payload: bytes | None
    tokens: int

    @property
    def model_id(self) -> str:
        return self.operation.model_id

    @property
    def request_id(self) -> str:
        return self.operation.request_id

    @property
    def seq_id(self) -> int:
        return self.operation.seq_id

    @property
    def kind(self) -> OperationKind:
        return self.operation.kind

    @property
    def is_whole(self) -> bool:
        return self.start == 0 and self.end == self.total_datums

    @property
    def is_final(self) -> bool:
        return self.end == self.total_datums


type _DispatchItem = _AcceptOperation | _UnloadOperation | Operation | _ExecutionSlice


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
    virtual_time: float = 0.0
    chunk_progress: _ChunkProgress | None = None
    dirty_gradients_error: str | None = None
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
        max_forward_backward_tokens: int | None = None,
        usage: ContainerUsage | None = None,
        capture_store: CaptureStore | None = None,
        supported_captures: frozenset[str] = ALL_CAPTURES,
        auto_apply_mask: bool = True,
        max_capture_concurrency: int = 16,
        capture_fetch_timeout_s: float = 600.0,
        monotonic: Callable[[], float] = time.monotonic,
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
        if max_forward_backward_tokens is not None and max_forward_backward_tokens < 1:
            raise ValueError("max_forward_backward_tokens must be positive")
        if max_capture_concurrency < 1:
            raise ValueError("max_capture_concurrency must be positive")
        if capture_fetch_timeout_s <= 0:
            raise ValueError("capture_fetch_timeout_s must be positive")
        self.executor = executor
        self.observer = observer
        self.usage = usage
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
        self.max_forward_backward_tokens = max_forward_backward_tokens
        self._checkpoint_inflight: set[str] = set()
        self._sampler_inflight: set[str] = set()
        self._executing_models: set[str] = set()
        self._virtual_clock = 0.0
        self._backlogged_models: set[str] = set()
        self._monotonic = monotonic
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
                    virtual_time=self._virtual_clock,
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
                            if (
                                model.chunk_progress is not None
                                and model_id not in self._executing_models
                            ):
                                self.observer.finish(
                                    model.chunk_progress.operation,
                                    FutureState(FutureStatus.FAILED),
                                )
                            for pending in model.buffered.values():
                                self.observer.finish(
                                    pending, FutureState(FutureStatus.FAILED)
                                )
                        model.chunk_progress = None
                        for task in model.capture_pending.values():
                            task.cancel()
                        model.capture_pending.clear()
                        model.buffered.clear()
                        self._backlogged_models.discard(model_id)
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
                if busy and self._closing:
                    self._observe_state(tuple(self._models), "idle")
                    busy = False
                while not self._closing and (operations := self._ready_batch()) is None:
                    if busy:
                        self._observe_state(tuple(self._models), "idle")
                        busy = False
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
                assert operations is not None
                dispatched_solo = len(self._models) <= 1
                self._consume_ready(operations)
                executing = tuple(
                    dict.fromkeys(
                        item.model_id
                        for item in operations
                        if isinstance(item, Operation | _ExecutionSlice)
                    )
                )
                self._executing_models.update(executing)
            busy = True
            working_since = time.monotonic()
            try:
                first = operations[0]
                if isinstance(first, _AcceptOperation):
                    await self._run_accept(first)
                    continue
                if isinstance(first, _UnloadOperation):
                    await self._run_unload(first)
                    continue
                if isinstance(first, Operation):
                    if first.kind == OperationKind.SKIP:
                        assert isinstance(first.payload, SkipPayload)
                        async with self._lock:
                            self._finish(
                                first,
                                FutureState(
                                    FutureStatus.FAILED, error=first.payload.error
                                ),
                            )
                        continue
                    if first.capture_error is not None:
                        async with self._lock:
                            self._finish(
                                first,
                                FutureState(
                                    FutureStatus.FAILED, error=first.capture_error
                                ),
                            )
                        continue
                    if first.kind in {
                        OperationKind.FORWARD_BACKWARD,
                        OperationKind.OPTIM_STEP,
                    }:
                        async with self._lock:
                            dirty_error = (
                                model.dirty_gradients_error
                                if (model := self._models.get(first.model_id))
                                is not None
                                else None
                            )
                            if dirty_error is not None:
                                self._finish(
                                    first,
                                    FutureState(FutureStatus.FAILED, error=dirty_error),
                                )
                        if dirty_error is not None:
                            continue
                    if first.kind in PERSISTED_OPERATIONS:
                        await self._capture_for_persistence(
                            first, advance_clock=dispatched_solo
                        )
                        continue
                    models = (first.model_id,)
                    self._observe_state(models, f"executing:{first.kind.value}")
                    mark(
                        "engine.op.exec_begin",
                        kind=first.kind.value,
                        request_ids=[first.request_id],
                    )
                    started = time.time()
                    mono_started = self._monotonic()
                    try:
                        result = await self.executor.execute(
                            first.model_id,
                            first.kind,
                            first.payload,
                        )
                        state = FutureState(FutureStatus.COMPLETE, result=result)
                        mark(
                            "engine.op.exec_end",
                            kind=first.kind.value,
                            request_ids=[first.request_id],
                            ok=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        error = _failure(exc, f"{first.kind.value} x1")
                        state = FutureState(FutureStatus.FAILED, error=error)
                        mark(
                            "engine.op.exec_end",
                            kind=first.kind.value,
                            request_ids=[first.request_id],
                            ok=False,
                        )
                    elapsed = max(
                        self._monotonic() - mono_started, _MIN_VIRTUAL_TIME_STEP
                    )
                    self._observe_span(
                        models,
                        first.kind.value,
                        "gpu",
                        started,
                        seq_ids=[first.seq_id],
                        n=1,
                        ok=state.status == FutureStatus.COMPLETE,
                    )
                    async with self._lock:
                        if (
                            first.kind == OperationKind.LOAD_WEIGHTS
                            and state.status == FutureStatus.COMPLETE
                            and (model := self._models.get(first.model_id)) is not None
                        ):
                            model.dirty_gradients_error = None
                        self._charge_virtual_time(
                            (first.model_id,), elapsed, advance_clock=dispatched_solo
                        )
                        self._finish(first, state)
                    mark(
                        "engine.op.finished",
                        kind=first.kind.value,
                        request_ids=[first.request_id],
                    )
                    continue

                slices = tuple(
                    item for item in operations if isinstance(item, _ExecutionSlice)
                )
                models = tuple(dict.fromkeys(item.model_id for item in slices))
                self._observe_state(models, f"executing:{first.kind.value}")
                mark(
                    "engine.op.exec_begin",
                    kind=first.kind.value,
                    request_ids=[item.request_id for item in slices],
                )
                started = time.time()
                mono_started = self._monotonic()
                try:
                    results = await self._execute_batch(slices)
                    states = tuple(
                        FutureState(FutureStatus.COMPLETE, result=result)
                        for result in results
                    )
                    mark(
                        "engine.op.exec_end",
                        kind=first.kind.value,
                        request_ids=[item.request_id for item in slices],
                        ok=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    error = _failure(exc, f"{first.kind.value} x{len(slices)}")
                    if len(slices) > 1 and (
                        first.kind == OperationKind.FORWARD
                        or isinstance(exc, TrainerOutOfMemory)
                    ):
                        # Forwards, and passes skipped after running out of memory, change no
                        # state: retry alone so one client's request doesn't fail the others.
                        states = tuple(
                            [await self._execute_alone(item) for item in slices]
                        )
                    else:
                        states = tuple(
                            FutureState(FutureStatus.FAILED, error=error)
                            for _ in slices
                        )
                    mark(
                        "engine.op.exec_end",
                        kind=first.kind.value,
                        request_ids=[item.request_id for item in slices],
                        ok=False,
                    )
                elapsed = max(self._monotonic() - mono_started, _MIN_VIRTUAL_TIME_STEP)
                self._observe_span(
                    models,
                    first.kind.value,
                    "gpu",
                    started,
                    seq_ids=[item.seq_id for item in slices],
                    n=len(slices),
                    ok=all(state.status == FutureStatus.COMPLETE for state in states),
                )
                finished_ops: list[tuple[Operation, FutureState]] = []
                to_merge: list[tuple[Operation, _ChunkProgress]] = []
                async with self._lock:
                    self._charge_batch_virtual_time(
                        slices, elapsed, advance_clock=dispatched_solo
                    )
                    for item, state in zip(slices, states, strict=True):
                        final_state, completed_progress = (
                            self._resolve_slice_completion(item, state)
                        )
                        if completed_progress is not None:
                            to_merge.append((item.operation, completed_progress))
                        elif final_state is not None:
                            finished_ops.append((item.operation, final_state))
                for op, progress in to_merge:
                    try:
                        merged = merge_forward_backward_results(
                            progress.results, progress.datum_counts
                        )
                        finished_ops.append(
                            (op, FutureState(FutureStatus.COMPLETE, result=merged))
                        )
                    except Exception as exc:  # noqa: BLE001
                        finished_ops.append(
                            (
                                op,
                                FutureState(
                                    FutureStatus.FAILED,
                                    error=_failure(exc, f"merge:{op.kind.value}"),
                                ),
                            )
                        )
                if finished_ops:
                    async with self._lock:
                        for op, state in finished_ops:
                            self._finish(op, state)
                    mark(
                        "engine.op.finished",
                        kind=first.kind.value,
                        request_ids=[op.request_id for op, _ in finished_ops],
                    )
            finally:
                if executing:
                    async with self._lock:
                        self._executing_models.difference_update(executing)

    async def _execute_batch(self, slices: tuple[_ExecutionSlice, ...]) -> tuple:
        results = await self.executor.execute_forward_backward_batch(
            tuple(
                Command(item.model_id, item.kind, item.payload, item.encoded_payload)
                for item in slices
            )
        )
        if len(results) != len(slices):
            raise RuntimeError("executor returned the wrong result count")
        return results

    async def _execute_alone(self, item: _ExecutionSlice) -> FutureState:
        try:
            (result,) = await self._execute_batch((item,))
        except Exception as exc:  # noqa: BLE001
            return FutureState(
                FutureStatus.FAILED, error=_failure(exc, item.kind.value)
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

    async def _capture_for_persistence(
        self, operation: Operation, *, advance_clock: bool = False
    ) -> None:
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
        mono_started = self._monotonic()
        try:
            capture = await self.executor.capture_snapshot(
                operation.model_id,
                operation.kind,
                operation.payload,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = max(self._monotonic() - mono_started, _MIN_VIRTUAL_TIME_STEP)
            self._observe_span(
                (operation.model_id,),
                name,
                "gpu",
                started,
                seq_ids=[operation.seq_id],
                ok=False,
            )
            async with self._lock:
                self._charge_virtual_time(
                    (operation.model_id,), elapsed, advance_clock=advance_clock
                )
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
        elapsed = max(self._monotonic() - mono_started, _MIN_VIRTUAL_TIME_STEP)
        async with self._lock:
            self._charge_virtual_time(
                (operation.model_id,), elapsed, advance_clock=advance_clock
            )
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

    def _charge_virtual_time(
        self,
        model_ids: tuple[str, ...],
        elapsed: float,
        *,
        advance_clock: bool = False,
    ) -> None:
        if not model_ids:
            return
        share = elapsed / len(model_ids)
        for model_id in model_ids:
            model = self._models.get(model_id)
            if model is not None:
                model.virtual_time += share
                if advance_clock:
                    self._virtual_clock = max(self._virtual_clock, model.virtual_time)

    def _charge_batch_virtual_time(
        self,
        slices: tuple[_ExecutionSlice, ...],
        elapsed: float,
        *,
        advance_clock: bool = False,
    ) -> None:
        tokens_by_model: dict[str, int] = {}
        for item in slices:
            tokens_by_model[item.model_id] = (
                tokens_by_model.get(item.model_id, 0) + item.tokens
            )
        total_tokens = sum(tokens_by_model.values())
        if total_tokens <= 0:
            self._charge_virtual_time(
                tuple(tokens_by_model), elapsed, advance_clock=advance_clock
            )
            return
        for model_id, tokens in tokens_by_model.items():
            model = self._models.get(model_id)
            if model is not None:
                model.virtual_time += elapsed * (tokens / total_tokens)
                if advance_clock:
                    self._virtual_clock = max(self._virtual_clock, model.virtual_time)

    def _resolve_slice_completion(
        self, item: _ExecutionSlice, state: FutureState
    ) -> tuple[FutureState | None, _ChunkProgress | None]:
        model = self._models.get(item.model_id)
        if model is None or model.unload is not None:
            return (
                state
                if state.status != FutureStatus.COMPLETE or item.is_final
                else FutureState(FutureStatus.FAILED),
                None,
            )
        if state.status != FutureStatus.COMPLETE:
            if (
                item.kind == OperationKind.FORWARD_BACKWARD
                and item.start > 0
                and model.dirty_gradients_error is None
            ):
                model.dirty_gradients_error = (
                    "model gradients are incomplete after a mid-batch "
                    "forward_backward failure; reload a checkpoint with "
                    "load_weights or recreate the training client"
                )
            if (
                model.chunk_progress is not None
                and model.chunk_progress.operation is item.operation
            ):
                model.chunk_progress = None
                if not item.is_final:
                    model.next_seq += 1
            return state, None
        if item.is_whole:
            return state, None
        if (
            model.chunk_progress is None
            or model.chunk_progress.operation is not item.operation
        ):
            return None, None
        model.chunk_progress.results.append(state.result)
        model.chunk_progress.datum_counts.append(item.end - item.start)
        if not item.is_final:
            return None, None
        progress = model.chunk_progress
        model.chunk_progress = None
        return None, progress

    def _next_datum_tokens(self, operation: Operation) -> int:
        payload = operation.payload
        if not isinstance(payload, ForwardBackwardInput) or not payload.data:
            return 0
        progress = self._models[operation.model_id].chunk_progress
        start = (
            progress.offset
            if progress is not None and progress.operation is operation
            else 0
        )
        if start >= len(payload.data):
            return 0
        return _datum_tokens(payload.data[start])

    @staticmethod
    def _has_mixed_routed_experts(operation: Operation) -> bool:
        payload = operation.payload
        if not isinstance(payload, ForwardBackwardInput) or len(payload.data) <= 1:
            return False
        has_routed = any(
            "routed_experts" in datum.loss_fn_inputs for datum in payload.data
        )
        return has_routed and not all(
            "routed_experts" in datum.loss_fn_inputs for datum in payload.data
        )

    def _slice_operation(
        self, operation: Operation, token_budget: int | None
    ) -> _ExecutionSlice:
        payload = operation.payload
        if not isinstance(payload, ForwardBackwardInput):
            raise ValueError("forward_backward requires a forward payload")
        data = payload.data
        total = len(data)
        progress = self._models[operation.model_id].chunk_progress
        start = (
            progress.offset
            if progress is not None and progress.operation is operation
            else 0
        )
        if total == 0:
            return _ExecutionSlice(
                operation=operation,
                start=0,
                end=0,
                total_datums=0,
                payload=payload,
                encoded_payload=operation.encoded_payload,
                tokens=0,
            )
        mixed_routed = start == 0 and self._has_mixed_routed_experts(operation)
        if (token_budget is None and start == 0) or mixed_routed:
            tokens = sum(_datum_tokens(datum) for datum in data)
            return _ExecutionSlice(
                operation=operation,
                start=0,
                end=total,
                total_datums=total,
                payload=payload,
                encoded_payload=operation.encoded_payload,
                tokens=tokens,
            )
        end = start
        tokens = 0
        while end < total:
            datum_tok = _datum_tokens(data[end])
            if (
                end > start
                and token_budget is not None
                and tokens + datum_tok > token_budget
            ):
                break
            tokens += datum_tok
            end += 1
        is_whole = start == 0 and end == total
        chunk_payload = (
            payload
            if is_whole
            else ForwardBackwardInput(
                data=list(data[start:end]),
                loss_fn=payload.loss_fn,
                loss_fn_config=payload.loss_fn_config,
            )
        )
        return _ExecutionSlice(
            operation=operation,
            start=start,
            end=end,
            total_datums=total,
            payload=chunk_payload,
            encoded_payload=operation.encoded_payload if is_whole else None,
            tokens=tokens,
        )

    def _ready_batch(
        self,
    ) -> tuple[_DispatchItem, ...] | None:
        lifecycle = self._ready_lifecycle()
        if lifecycle is not None:
            return (lifecycle,)
        load_waiting = any(
            isinstance(op, _AcceptOperation) and _has_checkpoint(op.spec)
            for op in self._lifecycle
        ) or any(
            model.ready.is_set()
            and model.unload is None
            and model.chunk_progress is None
            and (op := model.buffered.get(model.next_seq)) is not None
            and op.kind == OperationKind.LOAD_WEIGHTS
            and op.model_id not in self._sampler_inflight
            for model in self._models.values()
        )
        ready: list[Operation] = []
        for model in self._models.values():
            if not model.ready.is_set() or model.unload is not None:
                continue
            if model.chunk_progress is not None:
                ready.append(model.chunk_progress.operation)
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
            self._backlogged_models.clear()
            if self._models:
                self._virtual_clock = max(
                    self._virtual_clock,
                    max(model.virtual_time for model in self._models.values()),
                )
            return None

        ready_models = {op.model_id for op in ready}
        for model_id in ready_models - self._backlogged_models:
            model = self._models[model_id]
            if model.chunk_progress is None:
                model.virtual_time = max(model.virtual_time, self._virtual_clock)
        self._backlogged_models = ready_models

        ready.sort(
            key=lambda operation: (
                operation.kind not in SHORT_OPERATIONS,
                self._models[operation.model_id].virtual_time,
                operation.queued_at,
            )
        )

        leader = ready[0]
        if (
            leader.capture_error is not None
            or leader.kind not in BATCHED_OPERATIONS
            or (
                leader.kind == OperationKind.FORWARD_BACKWARD
                and self._models[leader.model_id].dirty_gradients_error is not None
            )
        ):
            return (leader,)

        limit = self.max_forward_backward_batch
        models = self.max_forward_backward_models
        key = self._forward_backward_batch_key(leader)
        use_token_budget = (
            self.max_forward_backward_tokens is not None and len(self._models) > 1
        )
        token_budget = self.max_forward_backward_tokens if use_token_budget else None

        first_slice = self._slice_operation(leader, token_budget)
        if self._has_mixed_routed_experts(leader):
            return (first_slice,)
        selected: list[_ExecutionSlice] = [first_slice]
        selected_models = {leader.model_id}
        batch_tokens = first_slice.tokens

        for operation in ready[1:]:
            if limit is not None and len(selected) >= limit:
                break
            if models is not None and len(selected_models) >= models:
                break
            if (
                operation.capture_error is None
                and operation.kind in BATCHED_OPERATIONS
                and not self._has_mixed_routed_experts(operation)
                and not (
                    operation.kind == OperationKind.FORWARD_BACKWARD
                    and self._models[operation.model_id].dirty_gradients_error
                    is not None
                )
                and self._forward_backward_batch_key(operation) == key
            ):
                if token_budget is not None:
                    remaining = token_budget - batch_tokens
                    if remaining <= 0:
                        break
                    if self._next_datum_tokens(operation) > remaining:
                        continue
                    item_slice = self._slice_operation(operation, remaining)
                else:
                    item_slice = self._slice_operation(operation, None)
                selected.append(item_slice)
                selected_models.add(operation.model_id)
                batch_tokens += item_slice.tokens

        if len(selected_models) == len(ready):
            cursors = [
                (item.model_id, item.seq_id + 1) for item in selected if item.is_whole
            ]
            while cursors and (limit is None or len(selected) < limit):
                next_cursors: list[tuple[str, int]] = []
                for model_id, seq_id in cursors:
                    if limit is not None and len(selected) >= limit:
                        break
                    model_state = self._models[model_id]
                    if seq_id in model_state.capture_pending:
                        continue
                    queued = model_state.buffered.get(seq_id)
                    if (
                        queued is None
                        or queued.capture_error is not None
                        or queued.kind not in BATCHED_OPERATIONS
                        or self._forward_backward_batch_key(queued) != key
                    ):
                        continue
                    if token_budget is not None:
                        remaining = token_budget - batch_tokens
                        if (
                            remaining <= 0
                            or self._next_datum_tokens(queued) > remaining
                        ):
                            continue
                        next_slice = self._slice_operation(queued, remaining)
                        if not next_slice.is_whole:
                            continue
                    else:
                        next_slice = self._slice_operation(queued, None)
                    selected.append(next_slice)
                    batch_tokens += next_slice.tokens
                    next_cursors.append((model_id, seq_id + 1))
                cursors = next_cursors

        return tuple(selected)

    def _consume_ready(
        self,
        operations: tuple[_DispatchItem, ...],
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
        if isinstance(first, Operation):
            if first.kind not in SHORT_OPERATIONS:
                self._virtual_clock = max(
                    self._virtual_clock, self._models[first.model_id].virtual_time
                )
            for item in operations:
                if not isinstance(item, Operation):
                    raise RuntimeError("operation batch contains mixed work")
                model = self._models[item.model_id]
                queued = model.buffered.pop(model.next_seq)
                if queued is not item:
                    raise RuntimeError("model operation changed before execution")
                model.next_seq += 1
            return

        dispatch_vt = min(
            self._models[item.model_id].virtual_time
            for item in operations
            if isinstance(item, _ExecutionSlice)
        )
        self._virtual_clock = max(self._virtual_clock, dispatch_vt)
        for item in operations:
            if not isinstance(item, _ExecutionSlice):
                raise RuntimeError("operation batch contains non-slice work")
            model = self._models[item.model_id]
            if item.start == 0:
                queued = model.buffered.pop(model.next_seq)
                if queued is not item.operation:
                    raise RuntimeError("model operation changed before execution")
                if item.is_final:
                    model.next_seq += 1
                else:
                    if model.chunk_progress is not None:
                        raise RuntimeError("chunked operation already in progress")
                    model.chunk_progress = _ChunkProgress(
                        operation=item.operation, offset=item.end
                    )
            else:
                progress = model.chunk_progress
                if progress is None or progress.operation is not item.operation:
                    raise RuntimeError(
                        "chunked operation state changed before execution"
                    )
                progress.offset = item.end
                if item.is_final:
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
