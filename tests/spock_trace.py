"""Run real coroutines one store call at a time and log the run for `spock trace`.

Each actor is a coroutine that stands for one container. It stops before every
store call, Modal call poll or cancel, and `Recorder.effect` that `gated` accepts.
A test then picks the interleaving, kills an actor between two calls, and reads
where each actor is and what each call returned.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import shutil
import subprocess
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal
import pytest
import uvicorn

from spindle.providers.contracts import InsertResult
from spindle.providers.local import InMemoryKeyValueStore

SPEC_DIR = Path(__file__).parent.parent / "spec"

_actor: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "spock_trace_actor", default=None
)


class Killed(BaseException):
    """Ends a killed actor at its next call: no handler or `finally` write survives."""


@dataclass
class Call:
    actor: str
    kind: str
    key: str
    value: Any = None
    result: Any = None


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now


class Recorder:
    def __init__(
        self,
        gated: Callable[[Call], bool] = lambda call: True,
        *,
        split_put_if_absent: bool = False,
    ) -> None:
        self.values = InMemoryKeyValueStore()
        self.kv = _GatedStore(self)
        self.clock = Clock()
        self.lines: list[dict[str, object]] = []
        self.finished_calls: set[str] = set()
        self.fail_cancel = False
        self._split_put_if_absent = split_put_if_absent
        self._gated = gated
        self._waiting: dict[str, Call] = {}
        self._go: dict[str, asyncio.Event] = {}
        self._settled: dict[str, asyncio.Event] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._killed: set[str] = set()
        self._abandoned: set[str] = set()

    async def start(self, actor: str, work: Coroutine[object, object, object]) -> None:
        """Run `work` as `actor` up to its first gated call."""

        async def run() -> object:
            _actor.set(actor)
            return await work

        settled = self._settled[actor] = asyncio.Event()
        self._go[actor] = asyncio.Event()
        self._tasks[actor] = asyncio.create_task(run())
        self._tasks[actor].add_done_callback(lambda _: settled.set())
        await settled.wait()

    async def step(self, actor: str) -> Call:
        """Let `actor` make the call it waits on and run to its next gated call."""
        call = self._waiting.pop(actor)
        self._settled[actor].clear()
        self._go[actor].set()
        await self._settled[actor].wait()
        return call

    async def finish(self, actor: str) -> None:
        while not self.finished(actor):
            await self.step(actor)

    async def kill(self, actor: str) -> None:
        self._killed.add(actor)
        if actor in self._waiting:
            await self.step(actor)
            self._tasks[actor].exception()

    def actors(self) -> tuple[str, ...]:
        return tuple(self._tasks)

    def waiting(self, actor: str) -> Call | None:
        return self._waiting.get(actor)

    def finished(self, actor: str) -> bool:
        return actor in self._tasks and self._tasks[actor].done()

    def outcome(self, actor: str) -> object:
        return self._tasks[actor].result()

    async def effect(self, kind: str, key: str = "") -> None:
        await self.call(kind, key, None, _nothing)

    async def call(
        self,
        kind: str,
        key: str,
        value: object,
        run: Callable[[], Awaitable[object]],
    ) -> object:
        actor = _actor.get()
        call = Call(actor or "", kind, key, value)
        if actor is not None:
            if actor in self._killed:
                raise Killed(actor)
            if actor in self._abandoned:
                raise asyncio.CancelledError
            if self._gated(call):
                self._waiting[actor] = call
                self._go[actor].clear()
                self._settled[actor].set()
                try:
                    await self._go[actor].wait()
                except asyncio.CancelledError:
                    # The test ended early: let the actor unwind instead of waiting again.
                    self._abandoned.add(actor)
                    raise
                if actor in self._killed:
                    raise Killed(actor)
        call.result = await run()
        return call.result

    def modal_call(self, call_id: str) -> SimpleNamespace:
        """Stands in for `modal.FunctionCall.from_id(call_id)`."""

        async def get(timeout: float | None = None) -> None:
            await self.effect("poll", call_id)
            if call_id not in self.finished_calls:
                raise TimeoutError

        async def cancel(terminate_containers: bool = False) -> None:
            await self.effect("cancel", call_id)
            if self.fail_cancel:
                raise modal.exception.ConnectionError("cancel failed")
            self.finished_calls.add(call_id)

        return SimpleNamespace(
            get=SimpleNamespace(aio=get), cancel=SimpleNamespace(aio=cancel)
        )

    def replace_modal(
        self, monkeypatch: pytest.MonkeyPatch, trainer_call_id: str = "fc-trainer"
    ) -> None:
        """Stand in for the Modal calls, tunnel and HTTP server a trainer container uses.

        `serve_engine` then stops at a "serve" effect while its server would run.
        """
        recorder = self
        tunnels = iter(range(1, 1_000))

        @contextmanager
        def forward(port: int) -> Iterator[SimpleNamespace]:
            yield SimpleNamespace(url=f"https://trainer-{next(tunnels)}.example")

        class Server:
            def __init__(self, config: uvicorn.Config) -> None:
                pass

            async def serve(self) -> None:
                await recorder.effect("serve")

        monkeypatch.setattr(modal.FunctionCall, "from_id", self.modal_call)
        monkeypatch.setattr(modal, "current_function_call_id", lambda: trainer_call_id)
        monkeypatch.setattr(modal, "forward", forward)
        monkeypatch.setattr(uvicorn, "Server", Server)

    async def snapshot(self) -> dict[str, object]:
        return dict(await self.values.list_items(""))

    def log(
        self,
        state: dict[str, object],
        action: str | None = None,
        *args: object,
    ) -> None:
        """Add one trace line. The first line is the initial state and has no action."""
        line: dict[str, object] = {"state": state}
        if action is not None:
            line = {"action": action, "args": list(args), "state": state}
        self.lines.append(line)

    def check(self, spec: str, model: str, trace: Path) -> None:
        """Check the logged run with `spock trace`, with every action and field seen."""
        spock = shutil.which("spock")
        if spock is None:
            pytest.skip("spock is not on PATH")
        trace.write_text("".join(json.dumps(line) + "\n" for line in self.lines))
        checked = subprocess.run(
            [
                spock,
                "trace",
                str(SPEC_DIR / spec),
                str(trace),
                "--model",
                model,
                "--require-all-actions",
                "--require-all-fields",
            ],
            capture_output=True,
            text=True,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr


async def _nothing() -> None:
    return None


class _GatedStore:
    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder
        self._values = recorder.values

    async def get(self, key: str) -> object | None:
        return await self._recorder.call(
            "get", key, None, lambda: self._values.get(key)
        )

    async def put(self, key: str, value: object) -> None:
        await self._recorder.call(
            "put", key, value, lambda: self._values.put(key, value)
        )

    async def put_if_absent(self, key: str, value: object) -> InsertResult:
        result = await self._recorder.call(
            "put_if_absent", key, value, lambda: self._values.put_if_absent(key, value)
        )
        assert isinstance(result, InsertResult)
        if not result.created and self._recorder._split_put_if_absent:
            existing = await self._recorder.call(
                "get_after_put", key, None, lambda: self._values.get(key)
            )
            return InsertResult(False, existing)
        return result

    async def delete(self, key: str) -> None:
        await self._recorder.call("delete", key, None, lambda: self._values.delete(key))

    async def list_keys(self, prefix: str) -> tuple[str, ...]:
        return await self._values.list_keys(prefix)

    async def list_items(self, *prefixes: str) -> tuple[tuple[str, object], ...]:
        return await self._values.list_items(*prefixes)
