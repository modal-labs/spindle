"""Tell a LoRA pool's Stitch run which bulletin snapshots its replicas keep staged."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import defaultdict, deque
from collections.abc import Collection, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import modal
from stitch import StitchClient, StitchError

from spindle.weight_sync.types import VersionRef

from .kv import shared_kv
from .lora_pool import LoraPoolSpec

VERSIONS_KEPT = 3
CONTROL_STATE_DICT = "stitch-control-state"

logger = logging.getLogger(__name__)
# Each call blocks until every replica has staged the change.
_calls = ThreadPoolExecutor(max_workers=32, thread_name_prefix="stitch-control")


def pool_key(pool: LoraPoolSpec) -> str:
    return f"lora_pool:{pool.app_name}"


def start_run(pool: LoraPoolSpec) -> dict[str, str]:
    """What callers need to publish to the pool; starts its run unless it already is."""
    control = modal.Cls.from_name(pool.app_name, "Control")()
    url = control.api.get_web_url()
    started = StitchClient(url).start(-1, kind="adapters")
    return {"control_url": url, "start_id": started["start_id"]}


def publish_snapshot(
    run: Mapping[str, Any], identity: str, *, withdrawn: bool = False
) -> None:
    StitchClient(run["control_url"]).publish_adapter(
        path=identity, withdrawn=withdrawn, start_id=run["start_id"]
    )


async def publish_snapshot_async(
    run: Mapping[str, Any], identity: str, *, withdrawn: bool = False
) -> None:
    await asyncio.get_running_loop().run_in_executor(
        _calls, lambda: publish_snapshot(run, identity, withdrawn=withdrawn)
    )


async def staged_snapshots(pool: LoraPoolSpec) -> list[str]:
    """The run's active snapshots, read without starting its control container."""
    try:
        state = await modal.Dict.from_name(CONTROL_STATE_DICT).get.aio(pool.run_id)
    except modal.exception.NotFoundError:
        return []
    return list((state or {}).get("snapshots", ()))


def stale_snapshots(staged: Iterable[str], live_models: Collection[str]) -> list[str]:
    """All but the newest VERSIONS_KEPT of each live model, and all of other models."""
    versions: dict[str | None, list[VersionRef]] = defaultdict(list)
    for identity in staged:
        ref = VersionRef.parse(identity)
        versions[ref.run_id].append(ref)
    stale = []
    for model_id, refs in versions.items():
        refs.sort(key=lambda ref: ref.version)
        stale += refs[:-VERSIONS_KEPT] if model_id in live_models else refs
    return [ref.identity for ref in stale]


async def withdraw_stale(
    pool: LoraPoolSpec, run: Mapping[str, Any], live_models: Collection[str]
) -> None:
    stale = stale_snapshots(await staged_snapshots(pool), live_models)
    results = await asyncio.gather(
        *(publish_snapshot_async(run, identity, withdrawn=True) for identity in stale),
        return_exceptions=True,
    )
    for identity, result in zip(stale, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("could not withdraw %s: %s", identity, result)


class StitchAdapterPublisher:
    """Stage each version a trainer saves before the first sample asks for it.

    Failures are only logged: a sample that finds its version missing publishes it.
    """

    def __init__(self, pool: LoraPoolSpec) -> None:
        self.pool = pool
        self._versions: dict[str, deque[int]] = defaultdict(deque)

    def __call__(self, model_id: str, version: int) -> None:
        versions = self._versions[model_id]
        if version not in versions:
            versions.append(version)
        stale = []
        while len(versions) > VERSIONS_KEPT:
            stale.append(VersionRef(model_id, versions.popleft()).identity)
        threading.Thread(
            target=self._publish,
            args=(VersionRef(model_id, version).identity, stale),
            name="stitch-publish",
            daemon=True,
        ).start()

    def _publish(self, identity: str, stale: list[str]) -> None:
        try:
            run = asyncio.run(shared_kv().get(pool_key(self.pool)))
            # The pool may not be deployed yet, or predate Stitch 0.1.
            if not isinstance(run, dict) or "control_url" not in run:
                return
            publish_snapshot(run, identity)
            for old in stale:
                publish_snapshot(run, old, withdrawn=True)
        except StitchError as error:
            logger.warning("could not stage %s: %s", identity, error)
        except Exception:
            logger.exception("could not stage %s", identity)
