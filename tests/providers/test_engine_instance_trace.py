"""Checks real `serve_engine` and `ModalEnginePlatform` runs against spec/engine_instance.spock."""

import asyncio
from pathlib import Path

import pytest

from spindle.engine import Engine
from spindle.errors import RecordNotFound
from spindle.providers.contracts import EngineInstance
from spindle.providers.modal import engines, serve
from spindle.providers.modal.engines import (
    STOPPED_GRACE_SECONDS,
    ModalEnginePlatform,
    instance_key,
)
from tests.spock_trace import Call, Recorder
from tests.support import EchoExecutor

CALL_ID = "fc-trainer"
READERS = ("r1",)
# The calls each kind of actor stops at: (call kind, key prefix).
GATES = {
    "boot": {("put", "engine_instance"), ("boot", ""), ("serve", "")},
    "read": {
        ("get", "engine_instance"),
        ("get", "engine_state"),
        ("poll", CALL_ID),
        ("get", "engine_stopped"),
    },
    "drain": {
        ("get", "engine_instance"),
        ("put", "engine_state"),
        ("get", "engine_stopped"),
        ("delete", "engine_state"),
    },
    "stop": {
        ("cancel", CALL_ID),
        ("put", "engine_stopped"),
        ("delete", "engine_instance"),
        ("delete", "engine_state"),
    },
    "sweep": {
        ("delete", "engine_instance"),
        ("delete", "engine_state"),
        ("delete", "engine_stopped"),
    },
}
ACTIONS = {
    ("read", "get", "engine_instance"): "read_record",
    ("read", "get", "engine_state"): "read_state",
    ("read", "poll", CALL_ID): "read_call",
    ("read", "get", "engine_stopped"): "read_stopped",
    ("drain", "get", "engine_instance"): "drain_begin",
    ("drain", "put", "engine_state"): "drain_put",
    ("drain", "get", "engine_stopped"): "drain_verify",
    ("drain", "delete", "engine_state"): "drain_undo",
    ("stop", "cancel", CALL_ID): "stop_cancel",
    ("stop", "put", "engine_stopped"): "stop_mark",
    ("stop", "delete", "engine_instance"): "stop_record",
    ("stop", "delete", "engine_state"): "stop_state",
    ("sweep", "delete", "engine_instance"): "sweep_record",
    ("sweep", "delete", "engine_state"): "sweep_state",
    ("sweep", "delete", "engine_stopped"): "sweep_stopped",
}
PCS = {
    "read_state": "ReadState",
    "read_call": "ReadCall",
    "read_stopped": "ReadStopped",
    "drain_put": "DrainPut",
    "drain_verify": "DrainVerify",
    "drain_undo": "DrainUndo",
    "stop_mark": "StopMark",
    "stop_record": "StopRecord",
    "stop_state": "StopState",
}


def _where(call: Call) -> tuple[str, str, str]:
    return call.actor.split(":")[0], call.kind, call.key.split(":")[0]


class EngineInstanceKeys:
    """Maps a recorded run onto the spec's state.

    Store fields come from the store, each program counter from the call its
    actor waits on, and the rest from what earlier calls carried and returned.
    """

    def __init__(self, recorder: Recorder, instance_id: str) -> None:
        self.recorder = recorder
        self.instance_id = instance_id
        self._boot = 0
        self._boot_ids = {"": 0}
        self._ready: set[int] = set()
        self._gone = False
        self._reported: dict[str, object] | None = None
        self._started = 0
        self._read = {
            reader: {"record": None, "draining": False, "view": "Unknown"}
            for reader in READERS
        }
        self._after_stop: set[str] = set()
        self._after_drain: set[str] = set()
        self._drain = "DrainIdle"
        self._drain_record: dict[str, object] | None = None
        self._drained = False
        self._stop_done = False

    @staticmethod
    def gated(call: Call) -> bool:
        role, kind, prefix = _where(call)
        return (kind, prefix) in GATES[role]

    def platform(self) -> ModalEnginePlatform:
        async def spawn(definition_id: str, instance_id: str) -> str:
            return CALL_ID

        return ModalEnginePlatform(self.recorder.kv, spawn)

    async def boot(self) -> None:
        """Start the next container of the trainer's Modal call."""
        self._boot += 1

        async def make_server() -> Engine:
            await self.recorder.effect("boot")
            return Engine(EchoExecutor())

        await self.recorder.start(
            f"boot:{self._boot}",
            serve.serve_engine(
                self.recorder.kv,
                make_server,
                definition_id="definition",
                revision="",
                instance_id=self.instance_id,
                notify_reconciler=False,
            ),
        )

    async def begin(self, role: str, reader: str = "") -> str:
        self._started += 1
        actor = f"{role}:{reader}:{self._started}"
        platform = self.platform()
        work = {
            "read": lambda: platform.get_instance(self.instance_id),
            "drain": lambda: platform.set_instance_state(self.instance_id, "draining"),
            "stop": lambda: platform.stop_instance(self.instance_id),
            "sweep": platform.list_instances,
        }[role]
        await self.recorder.start(actor, work())
        return actor

    async def step(self, actor: str, expected: str | None) -> None:
        """One call of `actor`. `expected` is the spec action, or None for a call the spec leaves out."""
        call = await self.recorder.step(actor)
        role, reader = actor.split(":")[:2]
        reader = reader if role == "read" else ""
        action = ACTIONS.get(_where(call))
        if role == "boot" and call.kind == "put":
            self._boot_ids[call.value["boot_id"]] = self._boot
            self._reported = self._record(call.value)
            action = {
                "starting": "serve_start",
                "running": "serve_ready",
                "stopped": "serve_exit",
            }[call.value["state"]]
            if action == "serve_ready":
                self._ready.add(self._boot)
        elif action == "read_record":
            self._read[reader] = {
                "record": self._record(call.result),
                "draining": False,
                "view": "Unknown",
            }
            for flag, readers in (
                (self._stop_done, self._after_stop),
                (self._drained, self._after_drain),
            ):
                readers.add(reader) if flag else readers.discard(reader)
        elif action == "read_state":
            self._read[reader]["draining"] = call.result is not None
        elif action == "drain_begin" and call.result is not None:
            self._drain_record = self._record(call.result)
        if self.recorder.finished(actor):
            self._finished(role, reader, actor)
        assert action == expected
        if action is not None:
            self.recorder.log(
                await self.state(), action, *([reader] if role == "read" else [])
            )

    def _finished(self, role: str, reader: str, actor: str) -> None:
        if role == "read":
            instance = self.recorder.outcome(actor)
            assert instance is None or isinstance(instance, EngineInstance)
            self._read[reader]["view"] = (
                "Absent" if instance is None else {"Is": instance.state.capitalize()}
            )
        elif role == "stop":
            self.recorder.outcome(actor)
            self._stop_done = True
        elif role == "drain":
            try:
                self.recorder.outcome(actor)
            except RecordNotFound:
                self._drain = "DrainFailed"
            else:
                self._drain = "DrainDone"
                self._drained = True

    def _record(self, value: object) -> dict[str, object] | None:
        if value is None:
            return None
        return {
            "state": value["state"].capitalize(),
            "boot": self._boot_ids[value["boot_id"]],
        }

    def _trainer(self) -> object:
        if self._gone:
            return "Gone"
        call = self.recorder.waiting(f"boot:{self._boot}")
        if call is None:
            return {"Exited": self._boot}
        state = call.value["state"] if call.kind == "put" else call.kind
        if state == "starting":
            return {"Queued": self._boot}
        if state == "serve" or (state == "stopped" and self._boot in self._ready):
            return {"Serving": self._boot}
        return {"Booting": self._boot}

    def _pc(self, role: str, reader: str, idle: str) -> str:
        call = next(
            (
                self.recorder.waiting(actor)
                for actor in self.recorder.actors()
                if actor.startswith(f"{role}:{reader}:")
                and self.recorder.waiting(actor) is not None
            ),
            None,
        )
        return idle if call is None else PCS.get(ACTIONS[_where(call)], idle)

    async def state(self) -> dict[str, object]:
        values = await self.recorder.snapshot()
        state: dict[str, object] = {
            "record": self._record(values.get(instance_key(self.instance_id))),
            "draining": engines.state_key(self.instance_id) in values,
            "stopped": engines.stopped_key(self.instance_id) in values,
            "call_done": CALL_ID in self.recorder.finished_calls,
            "trainer": self._trainer(),
            "reported": self._reported,
            "after_stop": sorted(self._after_stop),
            "after_drain": sorted(self._after_drain),
            "drain": self._pc("drain", "", self._drain),
            "drain_record": self._drain_record,
            "drained": self._drained,
            "stop": self._pc("stop", "", "StopIdle"),
            "stop_done": self._stop_done,
        }
        for reader in READERS:
            state[f"read[{reader}]"] = self._pc("read", reader, "ReadIdle")
            state[f"read_record[{reader}]"] = self._read[reader]["record"]
            state[f"read_draining[{reader}]"] = self._read[reader]["draining"]
            state[f"view[{reader}]"] = self._read[reader]["view"]
        return state

    async def retry(self) -> None:
        """Modal kills the container and retries the call in a new one."""
        await self.recorder.kill(f"boot:{self._boot}")
        await self.boot()
        self.recorder.log(await self.state(), "retry")

    async def vanish(self) -> None:
        await self.recorder.kill(f"boot:{self._boot}")
        self.recorder.finished_calls.add(CALL_ID)
        self._gone = True
        self.recorder.log(await self.state(), "vanish")

    async def crash(self, actor: str) -> None:
        await self.recorder.kill(actor)
        role = actor.split(":")[0]
        if role == "drain":
            self._drain = "DrainFailed"
        self.recorder.log(await self.state(), f"crash_{role}")


def test_trainer_and_control_plane_runs_conform_to_the_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> Recorder:
        recorder = Recorder(EngineInstanceKeys.gated)
        recorder.replace_modal(monkeypatch, CALL_ID)
        monkeypatch.setattr(engines, "time", recorder.clock)
        keys = EngineInstanceKeys(recorder, "")
        keys.instance_id = (
            await keys.platform().spawn_instance("definition")
        ).instance_id
        await keys.boot()
        recorder.log(await keys.state())

        async def read(reader: str, *actions: str) -> str | None:
            actor = await keys.begin("read", reader)
            for action in actions:
                await keys.step(actor, action)
            instance = recorder.outcome(actor)
            return instance.state if isinstance(instance, EngineInstance) else None

        async def trainer(*actions: str | None) -> None:
            for action in actions:
                await keys.step(f"boot:{keys._boot}", action)

        await trainer("serve_start")
        assert (
            await read("r1", "read_record", "read_state", "read_stopped", "read_call")
            == "starting"
        )
        await trainer(None, "serve_ready")

        drain = await keys.begin("drain")
        for action in ("drain_begin", "drain_put", "drain_verify"):
            await keys.step(drain, action)
        await keys.retry()
        await trainer("serve_start")
        assert (
            await read("r1", "read_record", "read_state", "read_stopped", "read_call")
            == "draining"
        )
        await trainer(None, "serve_ready")

        stop = await keys.begin("stop")
        await keys.step(stop, "stop_cancel")
        await keys.step(stop, "stop_mark")
        assert await read("r1", "read_record", "read_state", "read_stopped") is None
        late_drain = await keys.begin("drain")
        await keys.step(late_drain, "drain_begin")
        await keys.step(stop, "stop_record")
        await keys.step(stop, "stop_state")
        for action in ("drain_put", "drain_verify", "drain_undo"):
            await keys.step(late_drain, action)

        await trainer(None, "serve_exit")
        assert instance_key(keys.instance_id) in await recorder.snapshot()
        assert await read("r1", "read_record", "read_stopped") is None

        dying_drain = await keys.begin("drain")
        await keys.step(dying_drain, "drain_begin")
        await keys.step(dying_drain, "drain_put")
        await keys.crash(dying_drain)
        dying_stop = await keys.begin("stop")
        await keys.step(dying_stop, "stop_cancel")
        await keys.step(dying_stop, "stop_mark")
        await keys.crash(dying_stop)
        await keys.vanish()

        recorder.clock.now += STOPPED_GRACE_SECONDS
        sweep = await keys.begin("sweep")
        await keys.step(sweep, "sweep_record")
        await keys.step(sweep, "sweep_state")
        assert recorder.outcome(sweep) == ()
        recorder.clock.now += STOPPED_GRACE_SECONDS
        sweep = await keys.begin("sweep")
        await keys.step(sweep, "sweep_stopped")
        assert not [key for key in await recorder.snapshot() if keys.instance_id in key]
        return recorder

    recorder = asyncio.run(run())
    recorder.check("engine_instance.spock", "fixed", tmp_path / "trace.ndjson")
