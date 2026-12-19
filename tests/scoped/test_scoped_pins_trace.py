"""Check real `scoped_pins` + `reconcile_pins` runs against spec/scoped_pins.spock."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from spindle.providers.modal.scoped_pin_owner import reconcile_pins
from spindle.providers.modal.scoped_pins import (
    PIN_IDLE_SECONDS,
    PIN_LEASE_SECONDS,
    forget_pin_route,
    pin_demand,
    publish_pin,
    touch_pin,
)
from tests.spock_trace import Recorder

PIN_KEY = "pinned:m:1"


class _Registry:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}
        self.get = SimpleNamespace(aio=self._read)
        self.put = SimpleNamespace(aio=self._write)
        self.pop = SimpleNamespace(aio=self._remove)

    async def _read(self, key: str) -> object | None:
        return self.values.get(key)

    async def _write(self, key: str, value: object) -> None:
        self.values[key] = value

    async def _remove(self, key: str, default: object = None) -> object | None:
        return self.values.pop(key, default)


def test_scoped_pins_runs_conform_to_the_spec(tmp_path: Path) -> None:
    async def run() -> Recorder:
        recorder = Recorder()
        registry = _Registry()
        now = 1_000.0
        app_by_url: dict[str, str] = {}
        opened: set[str] = set()
        retired: set[str] = set()
        owner: object = "OwnerIdle"
        in_flight_repair: str | None = None
        resurrected_by_release = False

        def snapshot() -> dict[str, object]:
            records = registry.values.get("pin_records") or {}
            assert isinstance(records, dict)
            record = records.get(PIN_KEY)
            if isinstance(record, dict):
                has_record = True
                idle_elapsed = now - float(record["last_used"]) >= PIN_IDLE_SECONDS
                leases = sorted(record["leases"].keys())
                expired_leases = sorted(
                    k for k, exp in record["leases"].items() if exp <= now
                )
            else:
                has_record = False
                idle_elapsed = True
                leases = []
                expired_leases = []
            pub = registry.values.get(PIN_KEY)
            published = (
                app_by_url[pub["url"]] if isinstance(pub, dict) else None
            )
            return {
                "has_record": has_record,
                "idle_elapsed": idle_elapsed,
                "leases": leases,
                "expired_leases": expired_leases,
                "published": published,
                "retired": sorted(retired),
                "opened": sorted(opened),
                "owner": owner,
                "in_flight_repair": in_flight_repair,
                "resurrected_by_release": resurrected_by_release,
            }

        def log(action: str | None = None, *args: object) -> None:
            recorder.log(snapshot(), action, *args)

        log()

        # 1. Acquire l1, open a1 via real reconcile_pins, publish route.
        await touch_pin(registry, PIN_KEY, now=now, lease="l1")
        log("touch_acquire", "l1")

        stop = threading.Event()
        poll_gate = asyncio.Event()
        allow_open = asyncio.Event()
        app_closed = asyncio.Event()
        poll_done = asyncio.Event()
        demand_count = 0

        async def manage(
            action: str, model_id: str | None = None, route: object = None
        ) -> object:
            nonlocal demand_count, in_flight_repair, owner
            if action == "pin_demand":
                await poll_gate.wait()
                poll_gate.clear()
                demand_count += 1
                assert isinstance(route, dict)
                advertised = route.get(PIN_KEY)
                in_flight_repair = (
                    app_by_url[advertised["url"]]
                    if isinstance(advertised, dict)
                    else None
                )
                log("owner_poll_send")
                live = await pin_demand(registry, now=now, routes=route)
                in_flight_repair = None
                if PIN_KEY not in live and isinstance(owner, dict):
                    key_name = next(iter(owner.values()))
                    owner = {"OwnerClosing": key_name}
                log("pin_demand")
                poll_done.set()
                return live
            if action == "pin_route":
                assert isinstance(model_id, str) and isinstance(route, dict)
                accepted = await publish_pin(registry, model_id, route, now=now)
                atom = app_by_url[route["url"]]
                owner = {"OwnerServing": atom} if accepted else {"OwnerClosing": atom}
                log("publish_pin")
                return accepted
            if action == "forget_pin_route":
                assert isinstance(model_id, str) and isinstance(route, dict)
                await forget_pin_route(registry, model_id, route)
                atom = app_by_url[route["url"]]
                retired.add(atom)
                owner = "OwnerIdle"
                log("forget_pin_route")
                app_closed.set()
                return None
            raise AssertionError(action)

        @asynccontextmanager
        async def open_pin(key: str):
            nonlocal owner
            atom = f"a{len(opened) + 1}"
            url = f"https://pin-{atom}.example"
            app_by_url[url] = atom
            opened.add(atom)
            owner = {"OwnerOpening": atom}
            log("owner_start", atom)
            await allow_open.wait()
            try:
                yield {"url": url}
            finally:
                if isinstance(owner, dict) and next(iter(owner)) != "OwnerClosing":
                    owner = {"OwnerClosing": atom}
                    log("owner_fail")

        allow_open.set()
        owner_task = asyncio.create_task(
            reconcile_pins(manage, open_pin, stop, interval=0.001)
        )

        # Tick 1: reconcile_pins polls pin_demand, starts own(key) -> opens & publishes a1.
        poll_gate.set()
        await poll_done.wait()
        poll_done.clear()
        while owner != {"OwnerServing": "a1"}:
            await asyncio.sleep(0.002)

        # 2. Acquire l2, release l1, expire l2, advance idle window, and send a late
        # release of expired l2 (which must not resurrect demand).
        await touch_pin(registry, PIN_KEY, now=now, lease="l2")
        log("touch_acquire", "l2")
        await touch_pin(registry, PIN_KEY, now=now, lease="l1", release=True)
        log("touch_release", "l1")
        now += PIN_IDLE_SECONDS
        log("idle_tick")
        now += PIN_LEASE_SECONDS - PIN_IDLE_SECONDS
        log("expire_lease", "l2")
        await touch_pin(registry, PIN_KEY, now=now, lease="l2", release=True)
        log("touch_release", "l2")

        # Tick 2: pin_demand prunes expired demand and cancels a1 -> forget_pin_route.
        app_closed.clear()
        poll_gate.set()
        await poll_done.wait()
        poll_done.clear()
        await app_closed.wait()
        assert registry.values.get(PIN_KEY) is None

        # 3. Demand returns; exercise owner_fail + stale pin_demand refusal against a2.
        await touch_pin(registry, PIN_KEY, now=now, lease="l1")
        log("touch_acquire", "l1")
        poll_gate.set()
        await poll_done.wait()
        poll_done.clear()
        while owner != {"OwnerServing": "a2"}:
            await asyncio.sleep(0.002)

        # Stop reconcile_pins (driving real a2 close -> owner_fail -> forget_pin_route)
        # while a stale in-flight pin_demand carrying a2 is waiting to land.
        in_flight_repair = "a2"
        log("owner_poll_send")
        app_closed.clear()
        stop.set()
        owner_task.cancel()
        await asyncio.gather(owner_task, return_exceptions=True)
        await app_closed.wait()
        await pin_demand(
            registry, now=now, routes={PIN_KEY: {"url": "https://pin-a2.example"}}
        )
        in_flight_repair = None
        log("pin_demand")
        assert registry.values.get(PIN_KEY) is None
        return recorder

    recorder = asyncio.run(run())
    recorder.check("scoped_pins.spock", "fixed", tmp_path / "scoped_pins.ndjson")
