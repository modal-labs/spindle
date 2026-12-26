"""Promote staged full-parameter deltas and publish versions to Stitch v0.2.1 Control."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import modal
from stitch import ModeConflictError, StitchClient

from spindle.inference.fft_bulletin import FFTSnapshotBulletin, VersionRef
from spindle.providers.modal.deployment import APP_NAME_ENV
from spindle.providers.modal.fft_pool import FFTPoolSpec


@dataclass(frozen=True)
class StitchFFTControlTarget:
    """Resolved Stitch Control coordinates for one FFT latest pool."""

    control_url: str
    start_id: str
    start_version: int = -1

    def __post_init__(self) -> None:
        if not self.control_url:
            raise ValueError("control_url must be non-empty")
        if not self.start_id:
            raise ValueError("start_id must be non-empty")


def bulletin_board(bulletin_root: str, bulletin_volume: str) -> FFTSnapshotBulletin:
    return FFTSnapshotBulletin(
        bulletin_root,
        commit=modal.Volume.from_name(bulletin_volume, version=2).commit,
    )


def resolve_fft_control_from_env(model_id: str) -> StitchFFTControlTarget | None:
    """Resolve `(control_url, start_id, start_version)` for an FFT model's Stitch pool."""
    control_url = os.environ.get("SPINDLE_STITCH_CONTROL_URL")
    start_id = os.environ.get("SPINDLE_STITCH_START_ID")
    if control_url and start_id:
        return StitchFFTControlTarget(
            control_url=control_url.rstrip("/"),
            start_id=start_id,
            start_version=int(os.environ.get("SPINDLE_STITCH_START_VERSION", "-1")),
        )

    registry_name = os.environ.get("SPINDLE_SCOPED_REGISTRY")
    if registry_name:
        route = modal.Dict.from_name(registry_name).get("model:" + model_id)
        if (
            isinstance(route, dict)
            and route.get("control_url")
            and route.get("start_id")
        ):
            return StitchFFTControlTarget(
                control_url=str(route["control_url"]).rstrip("/"),
                start_id=str(route["start_id"]),
                start_version=int(route.get("start_version", -1)),
            )
        return None

    definition_id = os.environ.get("SPINDLE_DEFINITION_ID")
    if not definition_id:
        return None
    frontend = os.environ.get(APP_NAME_ENV, "spindle")
    spec = FFTPoolSpec(definition_id, model_id, True, 0, frontend=frontend)

    from spindle.providers.modal.kv import fft_pool_kv

    record = asyncio.run(fft_pool_kv().get(f"fft_pool:{spec.app_name}"))
    if (
        isinstance(record, dict)
        and record.get("control_url")
        and record.get("start_id")
    ):
        return StitchFFTControlTarget(
            control_url=str(record["control_url"]).rstrip("/"),
            start_id=str(record["start_id"]),
            start_version=int(record.get("start_version", -1)),
        )
    return None


def publish_staged(
    board: FFTSnapshotBulletin,
    *,
    ref: VersionRef,
    metadata: dict[str, Any],
    resolve_control: Callable[[str], StitchFFTControlTarget | None] | None = None,
    client_factory: Callable[[str], StitchClient] | None = None,
) -> dict[str, Any] | None:
    """Promote a staged delta into Volume v2 and publish the version to Stitch Control."""
    staging = board.staging_dir(ref)
    board.store(ref, staging, metadata=metadata)
    board.advance(ref)

    resolver = resolve_control or resolve_fft_control_from_env
    target = resolver(ref.run_id)
    if target is None:
        return None

    publication = board.publication_payload(ref)
    base_version = target.start_version if ref.version == 1 else ref.version - 1
    make_client = client_factory or (lambda url: StitchClient(url))
    for attempt in range(2):
        client = make_client(target.control_url)
        try:
            return client.publish_version(
                ref.version,
                start=target.start_version,
                start_id=target.start_id,
                base_version=base_version,
                publication=publication,
            )
        except ModeConflictError:
            if attempt == 0:
                refreshed = resolver(ref.run_id)
                if refreshed is not None and refreshed != target:
                    target = refreshed
                    base_version = (
                        target.start_version if ref.version == 1 else ref.version - 1
                    )
                    continue
            raise
    return None


def discard_staged(
    board: FFTSnapshotBulletin, *, ref: VersionRef, parent: VersionRef
) -> None:
    """Remove a publication that did not complete, keeping a pointer that moved."""
    current = board.read_latest(ref.run_id)
    if current is None or current == parent:
        shutil.rmtree(board.snapshot_dir(ref), ignore_errors=True)
    shutil.rmtree(board.staging_dir(ref), ignore_errors=True)
