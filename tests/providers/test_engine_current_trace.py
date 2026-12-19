"""Checks real `ModalEnginePlatform.ensure_instance` runs against spec/engine_current.spock."""

import asyncio
from pathlib import Path

import pytest

from spindle.providers.contracts import EngineInstance
from spindle.providers.modal.engines import (
    ModalEnginePlatform,
    current_instance_key,
    successor_key,
)
from tests.spock_trace import Call, Recorder

DEFINITION = "definition"
POINTER = current_instance_key(DEFINITION)
SUCCESSOR = successor_key("")
CALLERS = ("a", "b")
INSTANCES = ("i1", "i2", "i3", "i4")


class EngineCurrent:
    """Maps a recorded run onto the spec's state.

    Store fields come from the store, `usable` from the trainers' Modal calls,
    `pc` from the call each caller waits on, and the rest from what its earlier
    calls carried and returned.
    """

    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder
        self._instances: dict[str, str] = {}
        self._actor: dict[str, str] = {}
        self._stepped: set[str] = set()
        self._crashed: set[str] = set()
        self._stranded: set[str] = set()
        self._saw: dict[str, str | None] = {}
        self._hop: dict[str, str | None] = {}
        self._mine: dict[str, str | None] = {}
        self._got: dict[str, str | None] = {}

    @staticmethod
    def gated(call: Call) -> bool:
        return call.kind in {"spawn", "cancel"} or call.key.startswith(
            (POINTER, SUCCESSOR)
        )

    async def ensure(self, caller: str) -> str:
        async def spawn(definition_id: str, instance_id: str) -> str:
            await self.recorder.effect("spawn", instance_id)
            return f"fc-{instance_id}"

        actor = f"{caller}:{len(self.recorder.actors())}"
        self._actor[caller] = actor
        await self.recorder.start(
            actor,
            ModalEnginePlatform(self.recorder.kv, spawn).ensure_instance(DEFINITION),
        )
        return actor

    def handed_out(self, actor: str) -> str:
        instance = self.recorder.outcome(actor)
        assert isinstance(instance, EngineInstance)
        return self._instances[instance.instance_id]

    def _id(self, instance: str | None) -> str:
        return next(i for i, bound in self._instances.items() if bound == instance)

    async def step(self, caller: str, expected: str) -> None:
        actor = self._actor[caller]
        call = await self.recorder.step(actor)
        self._stepped.add(actor)
        waiting = self.recorder.waiting(actor)
        if call.kind == "spawn":
            action = "spawn"
            self._instances[call.key] = self._mine[caller] = next(
                i for i in INSTANCES if i not in self._instances.values()
            )
        elif call.kind == "cancel":
            action = "cancel"
            self._mine[caller] = None
        elif call.key.startswith(SUCCESSOR):
            action = "link" if call.kind == "get" else "claim"
            if call.kind == "get":
                self._hop[caller] = self._instances.get(call.result)
        elif call.kind == "get":
            action = "read"
            self._hop[caller] = self._got[caller] = None
            self._saw[caller] = (
                self._instances[waiting.key.removeprefix(SUCCESSOR)]
                if waiting is not None and waiting.key.startswith(SUCCESSOR)
                else None
            )
        elif call.kind == "put_if_absent":
            action = "claim"
        else:
            action = "publish" if self._mine.get(caller) else "help"
        if self.recorder.finished(actor):
            self._got[caller] = self.handed_out(actor)
            self._saw[caller] = self._hop[caller] = self._mine[caller] = None
        assert action == expected
        self.recorder.log(await self.state(), action, caller)

    def _pc(self, caller: str) -> str:
        actor = self._actor.get(caller)
        if caller in self._crashed:
            return "Crashed"
        if actor is None:
            return "Idle"
        call = self.recorder.waiting(actor)
        if call is None:
            return "Done"
        if call.kind in {"spawn", "cancel"}:
            return call.kind.capitalize()
        if call.key.startswith(SUCCESSOR):
            return "Link" if call.kind == "get" else "Claim"
        if call.kind == "get":
            if actor in self._stepped:
                return "Read"
            return "Done" if self._got.get(caller) else "Idle"
        if call.kind == "put_if_absent":
            return "Claim"
        return "Publish" if self._mine.get(caller) else "Help"

    def _usable(self) -> set[str]:
        return {
            instance
            for instance_id, instance in self._instances.items()
            if f"fc-{instance_id}" not in self.recorder.finished_calls
        }

    async def state(self) -> dict[str, object]:
        values = await self.recorder.snapshot()
        state: dict[str, object] = {
            "pointer": self._instances.get(values.get(POINTER)),
            "made": sorted(self._instances.values()),
            "usable": sorted(self._usable()),
            "stranded": sorted(self._stranded),
        }
        for instance in INSTANCES:
            state[f"successor[{instance}]"] = next(
                (
                    self._instances[value]
                    for key, value in values.items()
                    if key.startswith(SUCCESSOR)
                    and self._instances.get(key.removeprefix(SUCCESSOR)) == instance
                ),
                None,
            )
        for caller in CALLERS:
            state[f"pc[{caller}]"] = self._pc(caller)
            for name, field in (
                ("saw", self._saw),
                ("hop", self._hop),
                ("mine", self._mine),
                ("got", self._got),
            ):
                state[f"{name}[{caller}]"] = field.get(caller)
        return state

    async def fail(self, instance: str) -> None:
        """The trainer's Modal call ends."""
        self.recorder.finished_calls.add(f"fc-{self._id(instance)}")
        self._stranded.discard(instance)
        self.recorder.log(await self.state(), "fail", instance)

    async def crash(self, caller: str) -> None:
        values = await self.recorder.snapshot()
        mine = self._mine.get(caller)
        if mine is not None and self._id(mine) not in values.values():
            self._stranded.add(mine)
        await self.recorder.kill(self._actor[caller])
        self._crashed.add(caller)
        self._saw[caller] = self._hop[caller] = self._mine[caller] = None
        self.recorder.log(await self.state(), "crash", caller)

    async def restart(self, caller: str) -> None:
        self._crashed.discard(caller)
        del self._actor[caller]
        self.recorder.log(await self.state(), "restart", caller)

    async def lapse(self, instance: str) -> None:
        """Modal drops a successor link that nobody touched for 7 days."""
        await self.recorder.values.delete(successor_key(self._id(instance)))
        self.recorder.log(await self.state(), "lapse", instance)

    async def forget(self, instance: str) -> None:
        """Reuse a spec instance for a later trainer with a fresh id."""
        del self._instances[self._id(instance)]
        self.recorder.log(await self.state(), "forget", instance)


def test_ensure_instance_runs_conform_to_the_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> Recorder:
        recorder = Recorder(EngineCurrent.gated)
        current = EngineCurrent(recorder)
        recorder.replace_modal(monkeypatch)
        recorder.log(await current.state())

        async def steps(caller: str, *actions: str) -> None:
            for action in actions:
                await current.step(caller, action)

        first = await current.ensure("a")
        await steps("a", "read", "spawn", "claim")
        second = await current.ensure("b")
        await steps("b", "read")
        assert recorder.outcome(first) == recorder.outcome(second)

        await current.fail("i1")
        first = await current.ensure("a")
        second = await current.ensure("b")
        await steps("a", "read", "link")
        await steps("b", "read", "link")
        await steps("a", "spawn")
        await steps("b", "spawn")
        await steps("a", "claim")
        await steps("b", "claim", "cancel", "read", "link", "help", "read")
        await steps("a", "publish")
        assert current.handed_out(first) == current.handed_out(second) == "i2"
        assert current._usable() == {"i2"}

        await current.fail("i2")
        await current.ensure("a")
        await steps("a", "read", "link", "spawn")
        await current.crash("a")
        await current.restart("a")
        await current.fail("i4")
        await current.forget("i3")
        await current.forget("i4")
        await current.lapse("i1")
        await current.forget("i1")

        await current.ensure("b")
        await steps("b", "read", "link", "spawn", "claim", "publish")
        return recorder

    recorder = asyncio.run(run())
    recorder.check("engine_current.spock", "fixed", tmp_path / "trace.ndjson")
