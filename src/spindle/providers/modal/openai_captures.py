from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

import modal

from .kv import current_app_id


class DictCaptures:
    """One Modal Dict per capture, keyed by turn arrival order."""

    def __init__(self, app_id: str | None = None) -> None:
        self.app_id = app_id or current_app_id()

    def _name(self, capture_id: str) -> str:
        digest = hashlib.sha256(capture_id.encode()).hexdigest()[:24]
        return f"{self.app_id}-capture-{digest}"

    def _dict(self, capture_id: str) -> modal.Dict:
        return modal.Dict.from_name(self._name(capture_id), create_if_missing=True)

    async def append(self, capture_id: str, turn: dict[str, Any]) -> None:
        key = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
        await self._dict(capture_id).put.aio(key, turn)

    async def read(self, capture_id: str) -> list[dict[str, Any]]:
        items = [item async for item in self._dict(capture_id).items.aio()]
        return [turn for _, turn in sorted(items)]

    async def delete(self, capture_id: str) -> None:
        await modal.Dict.objects.delete.aio(self._name(capture_id), allow_missing=True)
