"""Trainer-side helpers: publish a version, constrain a rollout request.

These are what a training framework wires into its publish and request hooks. They
compose the Store and Pool ports, so they work with any backend — no Modal here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spindle.weight_sync.pool import Pool
from spindle.weight_sync.store import Store
from spindle.weight_sync.types import (
    VersionConstraint,
    VersionManifest,
    VersionRef,
    decide_pointer_move,
)

logger = logging.getLogger(__name__)


def publish_version(
    store: Store,
    pool: Pool | None,
    version_dir: str,
    *,
    run_id: str,
) -> VersionRef:
    """Publish one version from a framework-written directory (full or delta): derive the
    manifest from its HF index, write it durably, advance ``latest`` (rejecting a rewind),
    then wake the pool. Files land before the pointer moves, so a replica never sees a
    pointer to incomplete bytes."""
    manifest = VersionManifest.from_hf_index(version_dir, run_id=run_id)
    expected_dir = Path(manifest.ref.identity).name
    if Path(version_dir).name != expected_dir:
        raise ValueError(
            f"checkpoint index identifies {expected_dir!r}, but was published from "
            f"{Path(version_dir).name!r}"
        )
    missing = [
        name for name in manifest.files if not (Path(version_dir) / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"incomplete source version {version_dir}: missing " + ", ".join(missing)
        )
    expected = store.read_pointer()
    decide_pointer_move(expected, manifest.ref)  # rewind guard
    store.publish(manifest, version_dir)
    store.compare_and_advance_pointer(expected, manifest.ref)
    wake_pool(pool, manifest.ref)
    logger.info(
        "published %s: kind=%s files=%d",
        manifest.ref.identity,
        manifest.kind.value,
        len(manifest.files),
    )
    return manifest.ref


def wake_pool(pool: Pool | None, ref: VersionRef) -> None:
    """Best-effort pool wake: the pointer is already durable, so a transient control-plane
    error just costs latency (replicas self-sync on their next poll/startup)."""
    if pool is None:
        return
    try:
        pool.wake(pool.discover_replicas(), ref)
    except Exception:  # noqa: BLE001
        logger.warning(
            "pool wake failed for %s; replicas will self-sync",
            ref.identity,
            exc_info=True,
        )


def constrain_request(
    payload: dict[str, Any], *, latest: int | None = None, exact: int | None = None
) -> None:
    """Require version ``exact``, or at least version ``latest``, for one rollout request."""
    payload["weight_version"] = VersionConstraint(
        min_version=latest if exact is None else None, exact_version=exact
    ).to_payload()
