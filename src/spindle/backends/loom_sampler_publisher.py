"""Publish detached Loom weights in a subprocess and coalesce volume commits."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Buffer, Callable, Generator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from multiprocessing.shared_memory import SharedMemory
from typing import NamedTuple

import torch

from spindle.inference.bulletin import SnapshotBulletin
from spindle.weight_sync.types import VersionRef

from .loom_config import INKLING, inkling_sampler_target
from .loom_hf_checkpoint import (
    HF_CONFIG_FILENAME,
    HF_WEIGHTS_FILENAME,
    peft_config,
    peft_tensors,
)

_DTYPES = {torch.bfloat16: "BF16"}


@dataclass(frozen=True)
class CapturedLoomSamplerSnapshot:
    model_id: str
    base_model: str
    rank: int
    publish_version: int
    bulletin_root: str
    weights: dict[str, torch.Tensor]
    preset: str | None = None
    capture_s: float = 0.0


class Publication(NamedTuple):
    changed: bool
    size: int
    write_s: float


def _safetensors_parts(tensors: Mapping[str, torch.Tensor]) -> list[Buffer]:
    """Return the header, then each tensor's own memory instead of a serialized copy."""
    entries = {}
    end = 0
    for name, tensor in tensors.items():
        start, end = end, end + tensor.nbytes
        entries[name] = {
            "dtype": _DTYPES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [start, end],
        }
    header = json.dumps(
        {"__metadata__": {"format": "pt"}, **entries},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 8)
    return [
        len(header).to_bytes(8, "little") + header,
        *(t.flatten().view(torch.uint8).numpy().data for t in tensors.values()),
    ]


def publish_sampler_snapshot(snapshot: CapturedLoomSamplerSnapshot) -> Publication:
    """Write PEFT files from the captured tensors directly to SnapshotBulletin."""
    weights = peft_tensors(snapshot.weights)
    config = peft_config(
        weights,
        base_model=snapshot.base_model,
        rank=snapshot.rank,
        inference_mode=True,
    )
    if snapshot.preset == INKLING:
        config["target_modules"] = [
            inkling_sampler_target(name) for name in config["target_modules"]
        ]
    files = {
        HF_WEIGHTS_FILENAME: _safetensors_parts(weights),
        HF_CONFIG_FILENAME: [
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ],
    }
    started = time.perf_counter()
    changed = SnapshotBulletin(snapshot.bulletin_root).publish_files(
        VersionRef(snapshot.model_id, snapshot.publish_version), files
    )
    return Publication(
        changed=changed,
        size=sum(memoryview(part).nbytes for parts in files.values() for part in parts),
        write_s=time.perf_counter() - started,
    )


class CoalescedCommitter:
    """Writes that finish during a commit share the next commit and its outcome."""

    def __init__(self, commit_fn: Callable[[], None]) -> None:
        self._commit_fn = commit_fn
        self._commit_lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self._pending: Future[None] | None = None

    def commit(self) -> None:
        with self._batch_lock:
            leader = self._pending is None
            if self._pending is None:
                self._pending = Future()
            batch = self._pending

        if leader:
            with self._commit_lock:
                with self._batch_lock:
                    self._pending = None
                try:
                    self._commit_fn()
                except BaseException as exc:
                    batch.set_exception(exc)
                else:
                    batch.set_result(None)
        batch.result()


def _view_weights(
    shared: SharedMemory, shapes: Mapping[str, torch.Size]
) -> dict[str, torch.Tensor]:
    sizes = [shape.numel() for shape in shapes.values()]
    buffer = torch.frombuffer(shared.buf, dtype=torch.bfloat16, count=sum(sizes))
    return {
        name: part.view(shape)
        for (name, shape), part in zip(shapes.items(), buffer.split(sizes), strict=True)
    }


@contextmanager
def _shared_weights(
    weights: Mapping[str, torch.Tensor],
) -> Generator[tuple[SharedMemory, dict[str, torch.Size]]]:
    """Copy weights to one shared block that is freed even if its reader is killed."""
    shapes = {name: tensor.shape for name, tensor in weights.items()}
    size = sum(map(torch.Size.numel, shapes.values())) * torch.bfloat16.itemsize
    shared = SharedMemory(create=True, size=size)
    try:
        # Writing an unreserved page when /dev/shm is full kills the trainer with SIGBUS.
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(shared._fd, 0, size)
        for name, view in _view_weights(shared, shapes).items():
            view.copy_(weights[name])
        yield shared, shapes
    finally:
        shared.close()
        shared.unlink()


def _publish_shared(
    snapshot: CapturedLoomSamplerSnapshot,
    shared: SharedMemory,
    shapes: Mapping[str, torch.Size],
) -> Publication:
    with closing(shared):
        weights = _view_weights(shared, shapes)
        return publish_sampler_snapshot(replace(snapshot, weights=weights))


class SubprocessSamplerPublisher:
    """Publish Loom sampler snapshots off rank 0's GIL with coalesced volume commits."""

    def __init__(
        self,
        *,
        max_workers: int = 2,
        commit_fn: Callable[[], None] | None = None,
    ) -> None:
        self._committer = (
            CoalescedCommitter(commit_fn) if commit_fn is not None else None
        )
        self._max_workers = max_workers
        self._pool_lock = threading.Lock()
        self._pool = self._new_pool()

    def _new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self._max_workers, mp_context=mp.get_context("spawn")
        )

    def _write(
        self,
        snapshot: CapturedLoomSamplerSnapshot,
        shared: SharedMemory,
        shapes: Mapping[str, torch.Size],
    ) -> Publication:
        pool = self._pool
        try:
            return pool.submit(
                _publish_shared, replace(snapshot, weights={}), shared, shapes
            ).result()
        except BrokenProcessPool:
            with self._pool_lock:
                if self._pool is pool:
                    # Wait for the other workers to exit, since they may still be writing.
                    pool.shutdown(wait=True)
                    self._pool = self._new_pool()
            SnapshotBulletin(snapshot.bulletin_root).discard_staging(
                VersionRef(snapshot.model_id, snapshot.publish_version)
            )
            raise

    def publish(self, snapshot: CapturedLoomSamplerSnapshot) -> bool:
        started = time.perf_counter()
        with _shared_weights(snapshot.weights) as (shared, shapes):
            try:
                published = self._write(snapshot, shared, shapes)
            except BrokenProcessPool:
                # One killed worker fails every publish in the pool, so retry each once.
                published = self._write(snapshot, shared, shapes)
        written = time.perf_counter()
        # A retry can find the first attempt's local files after a failed volume commit.
        if self._committer is not None:
            self._committer.commit()
        committed = time.perf_counter()
        print(
            f"spindle_sampler_publish model={snapshot.model_id} "
            f"version={snapshot.publish_version} "
            f"bytes={published.size} capture_s={snapshot.capture_s:.3f} "
            f"handoff_s={written - started - published.write_s:.3f} "
            f"write_s={published.write_s:.3f} commit_s={committed - written:.3f}",
            flush=True,
        )
        return published.changed

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
