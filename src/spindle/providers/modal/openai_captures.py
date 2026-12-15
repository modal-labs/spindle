from __future__ import annotations

import time
import uuid
from typing import Any

import modal

from .kv import ModalVolumeStore


class VolumeCaptures:
    """Each capture is a folder of `<time>-<id>.json` turn files in a Modal Volume."""

    def __init__(self, volume: modal.Volume) -> None:
        self.volume = volume

    def _store(self, capture_id: str) -> ModalVolumeStore:
        return ModalVolumeStore(self.volume, capture_id)

    async def append(self, capture_id: str, turn: dict[str, Any]) -> None:
        key = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
        await self._store(capture_id).put(key, turn)

    async def read(self, capture_id: str) -> list[dict[str, Any]]:
        return [turn for _, turn in await self._store(capture_id).list_items("")]

    async def delete(self, capture_id: str) -> None:
        await self._store(capture_id).clear()


def openai_captures(frontend: str) -> VolumeCaptures:
    return VolumeCaptures(
        modal.Volume.from_name(
            f"{frontend}-oai-captures", create_if_missing=True, version=2
        )
    )
