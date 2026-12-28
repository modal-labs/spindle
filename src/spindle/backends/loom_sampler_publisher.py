"""Publish detached Loom weights in a subprocess and coalesce volume commits."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, replace

import torch
from safetensors.torch import save
from stitch.types import VersionRef

from spindle.inference.bulletin import SnapshotBulletin

from .loom_config import ERGO, INKLING, inkling_sampler_target
from .loom_hf_checkpoint import (
    HF_CONFIG_FILENAME,
    HF_WEIGHTS_FILENAME,
    peft_config,
    peft_tensors,
)


@dataclass(frozen=True)
class CapturedLoomSamplerSnapshot:
    model_id: str
    base_model: str
    rank: int
    publish_version: int
    bulletin_root: str
    weights: dict[str, torch.Tensor]
    preset: str | None = None


def _ergo_sampler_weights(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack both LoRA factors in the Q, K, V order used by SGLang's fused projection."""
    packed = {}
    for name, value in weights.items():
        if ".self_attn.q_proj." in name:
            value = torch.cat(
                [weights[name.replace("q_proj", f"{p}_proj")] for p in "qkv"]
            )
            name = name.replace(".self_attn.q_proj.", ".attention.wqkv.")
        elif ".self_attn.k_proj." in name or ".self_attn.v_proj." in name:
            continue
        else:
            name = name.replace(".self_attn.o_proj.", ".attention.wo.")
            name = name.replace(".mlp.shared_experts.", ".feed_forward.shared_")
        packed[name] = value
    return packed


def publish_sampler_snapshot(snapshot: CapturedLoomSamplerSnapshot) -> bool:
    """Serialize PEFT payloads in memory and write once directly to SnapshotBulletin."""
    weights = peft_tensors(snapshot.weights)
    if snapshot.preset == ERGO:
        weights = _ergo_sampler_weights(weights)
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
    return SnapshotBulletin(snapshot.bulletin_root).publish_bytes(
        VersionRef(snapshot.model_id, snapshot.publish_version),
        {
            HF_WEIGHTS_FILENAME: save(weights, metadata={"format": "pt"}),
            HF_CONFIG_FILENAME: json.dumps(
                config, sort_keys=True, separators=(",", ":")
            ).encode(),
        },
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


def _shared_weights(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # One shared storage keeps large adapters from using a file descriptor per tensor.
    sizes = [tensor.numel() for tensor in weights.values()]
    buffer = torch.empty(sum(sizes), device="cpu", dtype=torch.bfloat16).share_memory_()
    return {
        name: part.view_as(tensor).copy_(tensor)
        for (name, tensor), part in zip(
            weights.items(), buffer.split(sizes), strict=True
        )
    }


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
        self._pool = ProcessPoolExecutor(
            max_workers=max_workers, mp_context=mp.get_context("spawn")
        )

    def publish(self, snapshot: CapturedLoomSamplerSnapshot) -> bool:
        changed = self._pool.submit(
            publish_sampler_snapshot,
            replace(snapshot, weights=_shared_weights(snapshot.weights)),
        ).result()
        # A retry can find the first attempt's local files after a failed volume commit.
        if self._committer is not None:
            self._committer.commit()
        return changed

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
