"""Publish captured PEFT adapters to the sampler bulletin.

These helpers run on the sampler persistence lane and need neither a GPU nor
the training framework, so any LoRA backend can share them.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal
from safetensors.torch import save_file
from stitch.types import VersionRef

from spindle.inference.bulletin import SnapshotBulletin


@dataclass(frozen=True)
class CapturedAdapterSnapshot:
    model_id: str
    publish_version: int
    state: dict[str, Any]
    config: dict[str, Any]
    bulletin_root: str
    bulletin_volume: str
    writer: bool


def persist_adapter_snapshot(snapshot: CapturedAdapterSnapshot) -> bool:
    if not snapshot.writer:
        return False

    board = SnapshotBulletin(
        Path(snapshot.bulletin_root),
        commit=modal.Volume.from_name(
            snapshot.bulletin_volume,
            version=2,
        ).commit,
    )
    with tempfile.TemporaryDirectory(prefix="spindle-peft-") as temp:
        source = Path(temp)
        save_file(
            {name: snapshot.state[name] for name in sorted(snapshot.state)},
            str(source / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
        (source / "adapter_config.json").write_text(
            json.dumps(
                snapshot.config,
                sort_keys=True,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        return board.publish(
            VersionRef(snapshot.model_id, snapshot.publish_version),
            source,
        )
