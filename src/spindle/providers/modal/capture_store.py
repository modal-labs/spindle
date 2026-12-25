"""Modal Dict stability capture store (one Dict per session)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import random
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

import modal

from spindle.stability.codec import (
    DEFAULT_CHUNK_BYTES,
    CapturedSequence,
    Compression,
    header_is_expired,
    needed_chunk_keys,
    pack_capture,
    unpack_capture,
)
from spindle.stability.config import DEFAULT_CAPTURE_TTL_SECONDS
from spindle.stability.store import WriteStats, gather_or_cancel

from .kv import current_app_id

CAPTURE_RETRY_DELAYS_S = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_DICT_CONCURRENCY = 16
DEFAULT_DICT_CACHE_SIZE = 256
DEFAULT_DICT_CALL_TIMEOUT_S = 60.0


async def _retry_transient[T](call: Callable[[], Awaitable[T]]) -> T:
    for delay in (*CAPTURE_RETRY_DELAYS_S, None):
        try:
            return await call()
        except (
            modal.exception.ResourceExhaustedError,
            modal.exception.InternalError,
            modal.exception.ServiceError,
        ):
            if delay is None:
                raise
            await asyncio.sleep(delay * (1.0 + random.random()))
    raise AssertionError("unreachable")


def _short_digest(value: str) -> str:
    if not value:
        raise ValueError("identifier must be non-empty")
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def session_capture_dict_name(session_id: str, app_id: str) -> str:
    return f"{app_id}-captures-{_short_digest(session_id)}"


def model_route_dimensions(config: bytes) -> tuple[int | None, int | None]:
    """Read (num_hidden_layers, num_experts_per_tok) from the model's config.json."""
    try:
        raw = json.loads(config)
    except ValueError:
        return None, None
    if not isinstance(raw, dict):
        return None, None
    cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    layers = cfg.get("num_hidden_layers")
    topk = (
        cfg.get("num_experts_per_tok")
        or cfg.get("moe_num_experts_per_tok")
        or cfg.get("num_selected_experts")
    )
    return (
        int(layers) if isinstance(layers, int) and layers > 0 else None,
        int(topk) if isinstance(topk, int) and topk > 0 else None,
    )


class ModalDictCaptureStore:
    """One Modal Dict per session; chunks written concurrently, header written last."""

    def __init__(
        self,
        app_id: str | None = None,
        *,
        environment_name: str | None = None,
        ttl_seconds: float = DEFAULT_CAPTURE_TTL_SECONDS,
        max_concurrency: int = DEFAULT_DICT_CONCURRENCY,
        max_cached_dicts: int = DEFAULT_DICT_CACHE_SIZE,
        call_timeout_s: float = DEFAULT_DICT_CALL_TIMEOUT_S,
        clock: Callable[[], float] = time.time,
        dict_factory: Callable[[str], Any] | None = None,
        delete_dict: Callable[..., Awaitable[None]] | None = None,
        list_dicts: Callable[..., Awaitable[list[Any]]] | None = None,
    ) -> None:
        self.app_id = (
            app_id or os.environ.get("SPINDLE_FRONTEND_APP_ID") or current_app_id()
        )
        self.environment_name = environment_name
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._call_timeout_s = call_timeout_s
        self._max_cached_dicts = max(1, max_cached_dicts)
        self._dicts: OrderedDict[str, Any] = OrderedDict()
        self._dict_factory = dict_factory or self._default_dict
        self._delete_dict = delete_dict or modal.Dict.objects.delete.aio
        self._list_dicts = list_dicts or modal.Dict.objects.list.aio

    def _default_dict(self, name: str) -> modal.Dict:
        return modal.Dict.from_name(
            name,
            environment_name=self.environment_name,
            create_if_missing=True,
        )

    def _for_session(self, session_id: str) -> modal.Dict:
        handle = self._dicts.get(session_id)
        if handle is not None:
            self._dicts.move_to_end(session_id)
            return handle
        handle = self._dict_factory(session_capture_dict_name(session_id, self.app_id))
        self._dicts[session_id] = handle
        while len(self._dicts) > self._max_cached_dicts:
            self._dicts.popitem(last=False)
        return handle

    async def _call[T](self, call: Callable[[], Awaitable[T]]) -> T:
        # The timeout starts once a slot is free, so queueing behind other reads never fails a call.
        async with self._sem, asyncio.timeout(self._call_timeout_s):
            return await _retry_transient(call)

    async def _put(self, store: modal.Dict, key: str, value: object) -> None:
        await self._call(lambda: store.put.aio(key, value))

    async def _get(self, store: modal.Dict, key: str) -> object | None:
        return await self._call(lambda: store.get.aio(key))

    async def _pop(self, store: modal.Dict, key: str) -> object | None:
        return await self._call(lambda: store.pop.aio(key, None))

    @staticmethod
    def _chunk_key(sequence_id: str, attempt_id: str, key: str) -> str:
        return (
            f"chk:{sequence_id}:{attempt_id}:{key}"
            if attempt_id
            else f"chk:{sequence_id}:{key}"
        )

    async def write_sequence(
        self,
        sequence: CapturedSequence,
        *,
        target_chunk_bytes: int | None = DEFAULT_CHUNK_BYTES,
        compression: Compression = "none",
    ) -> WriteStats:
        t0 = time.perf_counter()
        packed = await asyncio.to_thread(
            pack_capture,
            sequence,
            target_chunk_bytes=target_chunk_bytes,
            compression=compression,
        )
        pack_s = time.perf_counter() - t0
        attempt_id = str(packed.header["attempt_id"])
        t1 = time.perf_counter()
        store = self._for_session(sequence.session_id)
        try:
            if packed.chunks:
                await gather_or_cancel(
                    *(
                        self._put(
                            store,
                            self._chunk_key(sequence.sequence_id, attempt_id, key),
                            data,
                        )
                        for key, data in packed.chunks
                    )
                )
            # Header is written last and names attempt_id so retries never mix chunks.
            await self._put(store, f"hdr:{sequence.sequence_id}", packed.header)
        except modal.exception.NotFoundError:
            self._dicts.pop(sequence.session_id, None)
            raise
        write_s = time.perf_counter() - t1
        return WriteStats(
            num_chunks=len(packed.chunks),
            total_chunk_bytes=packed.total_chunk_bytes,
            pack_seconds=pack_s,
            write_seconds=write_s,
        )

    async def read_sequence(
        self,
        session_id: str,
        sequence_id: str,
        *,
        fields: Iterable[str] | None = None,
    ) -> CapturedSequence | None:
        store = self._for_session(session_id)
        try:
            header = await self._get(store, f"hdr:{sequence_id}")
        except modal.exception.NotFoundError:
            self._dicts.pop(session_id, None)
            return None
        if not isinstance(header, dict):
            return None
        if header.get("session_id") != session_id:
            return None
        if header_is_expired(
            header, self.clock(), default_ttl_seconds=self.ttl_seconds
        ):
            return None
        attempt_id = str(header.get("attempt_id", ""))
        keys = needed_chunk_keys(header, fields)
        try:
            values = await gather_or_cancel(
                *(
                    self._get(store, self._chunk_key(sequence_id, attempt_id, key))
                    for key in keys
                )
            )
        except modal.exception.NotFoundError:
            self._dicts.pop(session_id, None)
            return None
        chunks: dict[str, bytes] = {}
        for key, value in zip(keys, values, strict=True):
            if not isinstance(value, (bytes, bytearray)):
                return None
            chunks[key] = bytes(value)
        return await asyncio.to_thread(unpack_capture, header, chunks, fields=fields)

    async def delete_session(self, session_id: str) -> None:
        self._dicts.pop(session_id, None)
        await self._delete_dict(
            session_capture_dict_name(session_id, self.app_id),
            allow_missing=True,
            environment_name=self.environment_name,
        )

    async def expire_before(self, now: float) -> int:
        prefix = f"{self.app_id}-captures-"
        dicts = await self._list_dicts(environment_name=self.environment_name or "")
        expired = 0
        for handle in dicts:
            name = getattr(handle, "name", None)
            if not isinstance(name, str) or not name.startswith(prefix):
                continue
            try:
                # Stream keys only so multi-MiB chunk values are never downloaded during sweep.
                header_keys = [
                    key
                    async for key in handle.keys.aio()
                    if isinstance(key, str) and key.startswith("hdr:")
                ]
            except modal.exception.NotFoundError:
                continue
            if not header_keys:
                continue
            for hdr_key in header_keys:
                try:
                    value = await self._get(handle, hdr_key)
                except modal.exception.NotFoundError:
                    break
                if not isinstance(value, dict):
                    continue
                if not header_is_expired(
                    value, now, default_ttl_seconds=self.ttl_seconds
                ):
                    continue
                seq_id = str(value["sequence_id"])
                attempt_id = str(value.get("attempt_id", ""))
                chunk_keys = [
                    self._chunk_key(seq_id, attempt_id, chunk["key"])
                    for chunk in value.get("chunks", ())
                ]
                with contextlib.suppress(modal.exception.NotFoundError):
                    await self._pop(handle, hdr_key)
                    if chunk_keys:
                        await gather_or_cancel(
                            *(self._pop(handle, k) for k in chunk_keys)
                        )
                expired += 1
        return expired
