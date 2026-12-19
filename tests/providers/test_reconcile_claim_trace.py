"""Checks real `request_reconcile` runs against spec/reconcile_claim.spock."""

import asyncio
from pathlib import Path

import pytest

from spindle.providers.modal import trainer_reconciler
from spindle.providers.modal.trainer_reconciler import (
    RECONCILE_CALL_KEY,
    RECONCILE_CLAIM_SECONDS,
    RECONCILE_REQUEST_PREFIX,
    RECONCILE_RIGHT_PREFIX,
    RECONCILE_START_KEY,
    RECONCILE_STARTED_AT_KEY,
    release_reconcile_call,
    request_reconcile,
)
from tests.spock_trace import Call, Recorder

RIGHT_PREFIX = RECONCILE_RIGHT_PREFIX
CALLERS = ("c1", "c2", "c3")


def _stale(stamp: object) -> bool:
    return not trainer_reconciler._younger_than(stamp, RECONCILE_CLAIM_SECONDS)


class ReconcileClaim:
    """Maps a recorded run onto the spec's state.

    A spec caller is one `request_reconcile` invocation. Store fields come from
    the store, `pc` from the call each invocation waits on, and the rest from
    what its earlier calls carried and returned.
    """

    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder
        self.fail_spawn = False
        self._actor: dict[str, str] = {}
        self._callers: dict[str, list[str]] = {}
        self._tokens: dict[str, tuple[str, str]] = {}
        self._calls: dict[str, str] = {}
        self._claimed: set[str] = set()
        self._post_recheck: set[str] = set()
        self._removing: dict[str, str] = {}
        self._wants: dict[str, dict[str, str]] = {}
        self._crashed: set[str] = set()
        self._expired: set[str] = set()
        self._abandoned: set[str] = set()
        self._lapsed = False

    @staticmethod
    def gated(call: Call) -> bool:
        if call.kind == "poll" or call.key == RECONCILE_STARTED_AT_KEY:
            return False
        if call.kind == "get_after_put" and call.key != RECONCILE_START_KEY:
            return False
        return True

    async def request(self, actor: str, *callers: str) -> None:
        """Start `request_reconcile`; each recursion takes the next spec caller."""
        self._callers[actor] = list(callers)

        async def spawn(delay: float) -> str:
            await self.recorder.effect("spawn")
            if self.fail_spawn:
                raise RuntimeError("spawn failed")
            call_id = f"fc-{len(self._calls) + 1}"
            self._calls[self._actor[actor]] = call_id
            return call_id

        await self.recorder.start(actor, request_reconcile(spawn, "definition"))
        self._note(actor)

    async def reconciler(self, caller: str) -> str:
        """Start the reconciler that `caller` spawned, at its release."""
        call_id = self._calls[caller]

        async def release() -> None:
            await release_reconcile_call(call_id)
            self.recorder.finished_calls.add(call_id)

        actor = f"reconciler:{call_id}"
        await self.recorder.start(actor, release())
        return actor

    def _note(self, actor: str) -> None:
        call = self.recorder.waiting(actor)
        if call is not None and call.key.startswith(RECONCILE_REQUEST_PREFIX):
            self._leave(self._actor.get(actor))
            self._actor[actor] = self._callers[actor].pop(0)
            self._claimed.discard(self._actor[actor])
            self._post_recheck.discard(self._actor[actor])
            return
        caller = self._actor[actor]
        if call is None:
            self._leave(caller)
        elif call.kind == "put_if_absent" and call.key == RECONCILE_START_KEY:
            self._tokens[call.value["token"]] = ("claim", caller)
        elif call.kind == "put_if_absent":
            self._tokens[call.value["token"]] = ("right", caller)
            kind, owner = self._tokens[call.key.removeprefix(RIGHT_PREFIX)]
            self._wants[caller] = {"OfClaim" if kind == "claim" else "OfTaker": owner}
            self._removing.setdefault(caller, owner)

    def _leave(self, caller: str | None) -> None:
        self._removing.pop(caller, None)
        self._wants.pop(caller, None)

    async def step(self, actor: str, expected: str) -> None:
        call = await self.recorder.step(actor)
        if actor.startswith("reconciler:"):
            action = "reconciler_check" if call.kind == "get" else "reconciler_release"
            caller = next(c for c, i in self._calls.items() if actor.endswith(i))
        else:
            caller = self._actor[actor]
            action = self._action(call, caller)
            if action == "claim" and call.result.created:
                self._claimed.add(caller)
            elif action == "tidy":
                if self._removing.get(caller) == caller:
                    self._post_recheck.add(caller)
                self._leave(caller)
            elif action == "post_recheck":
                self._post_recheck.discard(caller)
                self._claimed.discard(caller)
            self._note(actor)
        assert action == expected
        self.recorder.log(await self.state(), action, caller)

    def _action(self, call: Call, caller: str) -> str:
        if call.kind == "spawn":
            return "spawn"
        if call.key.startswith(RECONCILE_REQUEST_PREFIX):
            return "request"
        if call.key == RECONCILE_CALL_KEY:
            if call.kind == "put":
                return "publish"
            if caller in self._post_recheck:
                return "post_recheck"
            return "recheck" if caller in self._claimed else "check"
        if call.key == RECONCILE_START_KEY:
            return {
                "put_if_absent": "claim",
                "get_after_put": "claim_read",
                "get": "confirm",
                "delete": "delete",
            }[call.kind]
        return {"put_if_absent": "take_right", "delete": "tidy"}[call.kind]

    def _pc(self, caller: str) -> str:
        if caller in self._crashed:
            return "Crashed"
        call = next(
            (
                self.recorder.waiting(actor)
                for actor, bound in self._actor.items()
                if bound == caller and self.recorder.waiting(actor) is not None
            ),
            None,
        )
        if call is None or call.key.startswith(RECONCILE_REQUEST_PREFIX):
            return "Idle"
        if call.kind == "spawn":
            return "Spawn"
        if call.key == RECONCILE_CALL_KEY:
            if call.kind == "put":
                return "Publish"
            if caller in self._post_recheck:
                return "PostRecheck"
            return "Recheck" if caller in self._claimed else "Check"
        if call.key == RECONCILE_START_KEY:
            return {
                "put_if_absent": "Claim",
                "get_after_put": "ClaimRead",
                "get": "Confirm",
                "delete": "Delete",
            }[call.kind]
        return {"put_if_absent": "Right", "delete": "Tidy"}[call.kind]

    def _reconciler(self, caller: str) -> str:
        call_id = self._calls.get(caller)
        if call_id is None:
            return "Unspawned"
        if call_id in self.recorder.finished_calls:
            return "Finished"
        waiting = self.recorder.waiting(f"reconciler:{call_id}")
        return "Releasing" if waiting and waiting.kind == "delete" else "Running"

    def _holder(self, stamp: object) -> str | None:
        return None if stamp is None else self._tokens[stamp["token"]][1]

    async def state(self) -> dict[str, object]:
        values = await self.recorder.snapshot()
        start = values.get(RECONCILE_START_KEY)
        if start is not None and _stale(start):
            self._expired.add(self._holder(start))
            self._lapsed = True
        rights: dict[tuple[str, str], str | None] = {}
        for key, stamp in values.items():
            if key.startswith(RIGHT_PREFIX):
                rights[self._tokens[key.removeprefix(RIGHT_PREFIX)]] = self._holder(
                    stamp
                )
                if _stale(stamp):
                    self._abandoned.add(self._holder(stamp))
        published = values.get(RECONCILE_CALL_KEY)
        state: dict[str, object] = {
            "start": self._holder(start),
            "call": next(
                (c for c, call_id in self._calls.items() if call_id == published), None
            ),
            "expired": sorted(self._expired),
            "abandoned": sorted(self._abandoned),
            "pending": False,
            "lapsed": self._lapsed,
        }
        for caller in CALLERS:
            state[f"claim_rights[{caller}]"] = rights.get(("claim", caller))
            state[f"taker_rights[{caller}]"] = rights.get(("right", caller))
            state[f"reconciler[{caller}]"] = self._reconciler(caller)
            state[f"pc[{caller}]"] = self._pc(caller)
            state[f"removing[{caller}]"] = self._removing.get(caller)
            state[f"wants[{caller}]"] = self._wants.get(caller)
        return state

    async def age(self, seconds: float, expected: str, caller: str) -> None:
        """Advance the clock until one claim or one right outlives its lease."""
        before = (set(self._expired), set(self._abandoned))
        self.recorder.clock.now += seconds
        state = await self.state()
        assert [(expected, caller)] == [
            *(("expire", c) for c in self._expired - before[0]),
            *(("abandon", c) for c in self._abandoned - before[1]),
        ]
        self.recorder.log(state, expected, caller)

    async def crash(self, actor: str) -> None:
        caller = self._actor[actor]
        await self.recorder.kill(actor)
        self._crashed.add(caller)
        self._leave(caller)
        self.recorder.log(await self.state(), "crash", caller)

    async def lapse(self, kind: str, caller: str) -> None:
        """Modal drops a right key that nobody touched for 7 days."""
        values = await self.recorder.snapshot()
        (key,) = (
            key
            for key in values
            if key.startswith(RIGHT_PREFIX)
            and self._tokens[key.removeprefix(RIGHT_PREFIX)] == (kind, caller)
        )
        await self.recorder.values.delete(key)
        action = "lapse_claim_right" if kind == "claim" else "lapse_taker_right"
        self.recorder.log(await self.state(), action, caller)

    async def forget(self, caller: str) -> None:
        """Reuse a spec caller for a later invocation with fresh tokens."""
        self._calls.pop(caller, None)
        for flags in (
            self._crashed,
            self._expired,
            self._abandoned,
            self._claimed,
            self._post_recheck,
        ):
            flags.discard(caller)
        self._tokens = {t: o for t, o in self._tokens.items() if o[1] != caller}
        self.recorder.log(await self.state(), "forget", caller)


RELEASE = ("take_right", "confirm", "delete", "tidy")


def test_request_reconcile_runs_conform_to_the_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> Recorder:
        recorder = Recorder(ReconcileClaim.gated, split_put_if_absent=True)
        claim = ReconcileClaim(recorder)
        monkeypatch.setattr(trainer_reconciler, "shared_kv", lambda: recorder.kv)
        monkeypatch.setattr(trainer_reconciler, "time", recorder.clock)
        recorder.replace_modal(monkeypatch)
        recorder.log(await claim.state())

        await claim.request("first", "c1")
        for action in ("request", "check", "claim", "recheck", "spawn", "publish"):
            await claim.step("first", action)
        for action in (*RELEASE, "post_recheck"):
            await claim.step("first", action)
        assert recorder.outcome("first") == "fc-1"

        await claim.request("while-running", "c2")
        await claim.step("while-running", "request")
        await claim.step("while-running", "check")
        assert recorder.outcome("while-running") is None

        reconciler = await claim.reconciler("c1")
        await claim.step(reconciler, "reconciler_check")
        await claim.step(reconciler, "reconciler_release")

        await claim.request("dies-with-claim", "c3")
        for action in ("request", "check", "claim", "recheck"):
            await claim.step("dies-with-claim", action)
        await claim.crash("dies-with-claim")
        await claim.age(RECONCILE_CLAIM_SECONDS, "expire", "c3")

        await claim.request("dies-with-right", "c2")
        for action in ("request", "check", "claim", "claim_read", "take_right"):
            await claim.step("dies-with-right", action)
        await claim.crash("dies-with-right")
        await claim.age(RECONCILE_CLAIM_SECONDS, "abandon", "c2")

        await claim.forget("c1")
        await claim.request("inherits", "c1")
        for action in (
            "request",
            "check",
            "claim",
            "claim_read",
            "take_right",
            *RELEASE[:3],
        ):
            await claim.step("inherits", action)
        assert RECONCILE_START_KEY not in await recorder.snapshot()
        await claim.crash("inherits")

        await claim.lapse("right", "c2")
        await claim.lapse("claim", "c3")
        for caller in ("c3", "c2", "c1"):
            await claim.forget(caller)
        assert not [
            key
            for key in await recorder.snapshot()
            if key == RECONCILE_START_KEY or key.startswith(RIGHT_PREFIX)
        ]

        claim.fail_spawn = True
        await claim.request("spawn-fails", "c1")
        for action in ("request", "check", "claim", "recheck", "spawn", *RELEASE):
            await claim.step("spawn-fails", action)
        with pytest.raises(RuntimeError, match="spawn failed"):
            recorder.outcome("spawn-fails")
        return recorder

    recorder = asyncio.run(run())
    recorder.check("reconcile_claim.spock", "fixed", tmp_path / "trace.ndjson")
