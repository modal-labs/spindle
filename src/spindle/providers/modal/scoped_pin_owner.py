"""Keep Stitch pinned sampler runs alive in the process owning spindle.run."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
from contextlib import AsyncExitStack, asynccontextmanager

from stitch import stop_run

log = logging.getLogger(__name__)


async def reconcile_pins(manage, open_pin, stop, *, interval=1.0):
    # App startup yields a gateway before GPU readiness. Limit concurrent app
    # provisioning, but don't let one slow startup block polling or idle cleanup.
    starting = asyncio.Semaphore(2)
    tasks = {}
    routes = {}

    async def own(key):
        route = None
        try:
            async with AsyncExitStack() as stack:
                async with starting:
                    route = await stack.enter_async_context(open_pin(key))
                    accepted = await manage("pin_route", model_id=key, route=route)
                if accepted:
                    routes[key] = route
                    await asyncio.Future()  # Cancellation closes the owned app.
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Pinned sampler failed; demand will be retried: %s", key)
            await asyncio.sleep(5)
        finally:
            routes.pop(key, None)
            if route is not None:
                try:
                    await manage("forget_pin_route", model_id=key, route=route)
                except Exception:
                    log.exception("Could not remove pinned route: %s", key)

    try:
        while not stop.is_set():
            try:
                demand = await manage("pin_demand", route=dict(routes))
                for key, task in list(tasks.items()):
                    if task.done():
                        if not task.cancelled():
                            await task
                        del tasks[key]
                    elif key not in demand and not task.cancelling():
                        routes.pop(key, None)
                        task.cancel()
                for key in demand:
                    if key not in tasks:
                        tasks[key] = asyncio.create_task(own(key))
            except Exception:
                log.exception("Pinned demand reconciliation failed; will retry")
            await asyncio.sleep(interval)
    finally:
        for task in tasks.values():
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


class PinOwner:
    def __init__(self, manage, open_pin):
        self.stop = threading.Event()
        self.failure = None

        def run():
            try:
                asyncio.run(reconcile_pins(manage, open_pin, self.stop))
            except BaseException as exc:
                self.failure = exc
                log.exception("Pinned sampler owner failed")

        self.thread = threading.Thread(
            target=run, name="spindle-pinned-apps", daemon=True
        )
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=120)
        if self.thread.is_alive():
            raise TimeoutError("Pinned sampler contexts did not close within 120s")
        if self.failure:
            raise RuntimeError("Pinned sampler owner failed") from self.failure


@asynccontextmanager
async def open_pinned_app(
    key, *, engine, name, image_id, registry_name, pool, proxy_secret
):
    from .scoped import deploy_scoped_stitch_pool

    # SDK checkpoint-created models use IDs such as "<session>:train:1".
    _, model_and_version = key.split(":", 1)
    model_id, version = model_and_version.rsplit(":", 1)
    run_id = name + "-pin-" + hashlib.sha256(key.encode()).hexdigest()[:12]
    route = await asyncio.to_thread(
        deploy_scoped_stitch_pool,
        engine,
        run_id=run_id,
        model_id=model_id,
        version=int(version),
        latest=False,
        pool=pool,
        image=image_id,
    )
    try:
        yield route
    finally:
        await asyncio.to_thread(stop_run, run_id, clear_state=True)
