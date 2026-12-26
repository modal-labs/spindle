"""Publish detached Loom LoRA weights via Stitch v0.2.1 MultiLoraSync."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .stitch_adapters import (
    CoalescedCommitter,
    StitchAdapterPublisher,
    StitchControlTarget,
    lora_sync_mode_from_env,
    resolve_stitch_control_from_env,
)

__all__ = [
    "CapturedLoomSamplerSnapshot",
    "CoalescedCommitter",
    "StitchLoomSamplerPublisher",
]


@dataclass(frozen=True)
class CapturedLoomSamplerSnapshot:
    model_id: str
    base_model: str
    rank: int
    publish_version: int
    adapters_root: str
    adapter_config: dict[str, Any]
    weights: dict[str, torch.Tensor]
    preset: str | None = None


class StitchLoomSamplerPublisher:
    """Publishes Loom sampler snapshots via Stitch MultiLoraSync with coalesced commits."""

    def __init__(
        self,
        adapters_root: str,
        *,
        mode: str | None = None,
        commit_fn: Callable[[], None] | None = None,
        resolve_control: Callable[[], StitchControlTarget | None] | None = None,
        sync_factory: Callable[..., Any] | None = None,
        process_group: object = None,
    ) -> None:
        resolved_mode = lora_sync_mode_from_env() if mode is None else mode
        self._committer = (
            CoalescedCommitter(commit_fn) if commit_fn is not None else None
        )
        self._publisher = StitchAdapterPublisher(
            adapters_root,
            mode=resolved_mode,
            commit=self._committer.commit if self._committer is not None else None,
            resolve_control=(
                resolve_control
                if resolve_control is not None
                else (lambda: resolve_stitch_control_from_env(resolved_mode))
            ),
            sync_factory=sync_factory,
            process_group=process_group,
            codec="auto",
        )

    def publish(self, snapshot: CapturedLoomSamplerSnapshot) -> dict[str, Any]:
        return self._publisher.publish_tensors(
            snapshot.model_id,
            snapshot.publish_version,
            snapshot.weights,
            adapter_config=snapshot.adapter_config,
        )

    def close(self) -> None:
        return None
