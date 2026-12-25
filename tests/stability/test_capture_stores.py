from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncGenerator
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from spindle.errors import RequestRejected
from spindle.inference.sampling import sample_task
from spindle.providers.modal.capture_store import ModalDictCaptureStore
from spindle.stability import CapturedSequence, CaptureStore, InMemoryCaptureStore


class _FakeModalDict:
    def __init__(self, name: str) -> None:
        self.name = name
        self.data: dict[str, object] = {}
        self.put = SimpleNamespace(aio=self._put)
        self.get = SimpleNamespace(aio=self._get)
        self.pop = SimpleNamespace(aio=self._pop)
        self.keys = SimpleNamespace(aio=self._keys)
        self.items = SimpleNamespace(aio=self._items_forbidden)

    async def _put(self, key: str, value: object) -> None:
        self.data[key] = value

    async def _get(self, key: str) -> object | None:
        return self.data.get(key)

    async def _pop(self, key: str, default: object = None) -> object | None:
        return self.data.pop(key, default)

    async def _keys(self) -> AsyncGenerator[str]:
        for key in list(self.data):
            yield key

    async def _items_forbidden(self) -> AsyncGenerator[tuple[str, object]]:
        raise AssertionError("expire_before must iterate keys(), not items()")
        yield ("", None)  # pragma: no cover


def _make_sequence(
    session_id: str = "sess-a",
    sequence_id: str = "req-1:0",
    *,
    created_at: float = 1000.0,
    ttl_seconds: float | None = None,
) -> CapturedSequence:
    prompt = np.array([1, 2, 3, 4], dtype=np.int64)
    response = np.array([10, 11, 12], dtype=np.int64)
    routes = np.arange(6 * 2 * 4, dtype=np.int16).reshape(6, 2, 4)
    mask_ids = np.array([10, 20, 11, 21, 12, 22], dtype=np.int64)
    mask_offsets = np.array([0, 2, 4, 6], dtype=np.int64)
    mask_logprobs = np.array([math.log(0.7), math.log(0.3)] * 3, dtype=np.float32)
    sampling_logprobs = np.array([math.log(0.7)] * 3, dtype=np.float32)
    return CapturedSequence(
        sequence_id=sequence_id,
        session_id=session_id,
        created_at=created_at,
        prompt_tokens=prompt,
        response_tokens=response,
        temperature=0.8,
        routed_experts=routes,
        sampling_mask_ids=mask_ids,
        sampling_mask_offsets=mask_offsets,
        sampling_mask_logprobs=mask_logprobs,
        sampling_logprobs=sampling_logprobs,
        ttl_seconds=ttl_seconds,
    )


def _build_store(kind: str, now: list[float]) -> CaptureStore:
    if kind == "memory":
        return InMemoryCaptureStore(ttl_seconds=100.0, clock=lambda: now[0])
    dicts: dict[str, _FakeModalDict] = {}

    def factory(name: str) -> _FakeModalDict:
        return dicts.setdefault(name, _FakeModalDict(name))

    async def delete_dict(
        name: str,
        *,
        allow_missing: bool = False,
        environment_name: str | None = None,
    ) -> None:
        dicts.pop(name, None)

    async def list_dicts(*, environment_name: str = "") -> list[_FakeModalDict]:
        return list(dicts.values())

    return ModalDictCaptureStore(
        app_id="ap-test",
        ttl_seconds=100.0,
        clock=lambda: now[0],
        dict_factory=factory,
        delete_dict=delete_dict,
        list_dicts=list_dicts,
    )


@pytest.mark.parametrize("kind", ["memory", "modal_dict"])
def test_capture_store_roundtrip_isolation_ttl_and_cleanup(kind: str) -> None:
    now = [1000.0]
    store = _build_store(kind, now)

    async def scenario() -> None:
        seq1 = _make_sequence("sess-a", "req-1:0", created_at=1000.0)
        seq2 = _make_sequence("sess-a", "req-2:0", created_at=1080.0)
        seq_b = _make_sequence("sess-b", "req-1:0", created_at=1000.0)
        stats = await store.write_sequence(seq1)
        assert stats.total_chunk_bytes > 0
        await store.write_sequence(seq2)
        await store.write_sequence(seq_b)

        # Full read matches written data.
        got = await store.read_sequence("sess-a", "req-1:0")
        assert got is not None
        np.testing.assert_array_equal(got.routed_experts, seq1.routed_experts)  # type: ignore[arg-type]
        np.testing.assert_array_equal(got.sampling_mask_ids, seq1.sampling_mask_ids)  # type: ignore[arg-type]

        # Selective read returns requested fields only.
        mask_only = await store.read_sequence(
            "sess-a", "req-1:0", fields={"sampling_mask"}
        )
        assert mask_only is not None
        assert mask_only.routed_experts is None
        assert mask_only.sampling_mask_logprobs is None
        np.testing.assert_array_equal(
            mask_only.sampling_mask_ids,
            seq1.sampling_mask_ids,  # type: ignore[arg-type]
        )

        # Cross-session isolation.
        assert await store.read_sequence("sess-other", "req-1:0") is None

        # TTL enforcement on read and expire_before(now) sweep.
        now[0] = 1150.0
        assert await store.read_sequence("sess-a", "req-1:0") is None
        assert await store.read_sequence("sess-a", "req-2:0") is not None
        removed = await store.expire_before(1150.0)
        assert removed == 2  # seq1 in sess-a and seq_b in sess-b
        assert await store.read_sequence("sess-a", "req-2:0") is not None

        # Session deletion removes remaining captures for sess-a.
        await store.delete_session("sess-a")
        assert await store.read_sequence("sess-a", "req-2:0") is None

    asyncio.run(scenario())


def test_modal_dict_expire_before_keeps_session_dict_alive() -> None:
    dicts: dict[str, _FakeModalDict] = {}
    deleted: list[str] = []

    async def delete_dict(
        name: str,
        *,
        allow_missing: bool = False,
        environment_name: str | None = None,
    ) -> None:
        deleted.append(name)
        dicts.pop(name, None)

    async def list_dicts(*, environment_name: str = "") -> list[_FakeModalDict]:
        return list(dicts.values())

    store = ModalDictCaptureStore(
        app_id="ap-test",
        ttl_seconds=100.0,
        clock=lambda: 1100.0,
        dict_factory=lambda name: dicts.setdefault(name, _FakeModalDict(name)),
        delete_dict=delete_dict,
        list_dicts=list_dicts,
    )

    async def scenario() -> None:
        await store.write_sequence(
            _make_sequence("sess-live", "req-old:0", created_at=900.0)
        )
        assert await store.expire_before(1050.0) == 1
        assert deleted == []
        assert len(dicts) == 1
        # A live session can keep writing after all older sequences expire.
        fresh = _make_sequence("sess-live", "req-new:0", created_at=1090.0)
        await store.write_sequence(fresh)
        assert await store.read_sequence("sess-live", "req-new:0") is not None

    asyncio.run(scenario())


def test_modal_dict_call_timeout_ignores_queueing_but_catches_stalls() -> None:
    dicts: dict[str, _FakeModalDict] = {}
    store = ModalDictCaptureStore(
        app_id="ap-test",
        max_concurrency=1,
        call_timeout_s=0.2,
        clock=lambda: 1000.0,
        dict_factory=lambda name: dicts.setdefault(name, _FakeModalDict(name)),
    )

    async def scenario() -> None:
        ids = [f"req-{i}:0" for i in range(4)]
        for sequence_id in ids:
            await store.write_sequence(_make_sequence("sess", sequence_id))
        (handle,) = dicts.values()
        fast_get = handle.get.aio

        async def slow_get(key: str) -> object | None:
            await asyncio.sleep(0.05)
            return await fast_get(key)

        handle.get = SimpleNamespace(aio=slow_get)
        reads = await asyncio.gather(*(store.read_sequence("sess", i) for i in ids))
        assert all(read is not None for read in reads)

        async def stalled_get(key: str) -> object | None:
            await asyncio.Event().wait()

        handle.get = SimpleNamespace(aio=stalled_get)
        with pytest.raises(TimeoutError):
            await store.read_sequence("sess", ids[0])
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_retry_attempt_id_prevents_chunk_mixing() -> None:
    dicts: dict[str, _FakeModalDict] = {}
    store = ModalDictCaptureStore(
        app_id="ap-test",
        clock=lambda: 1005.0,
        dict_factory=lambda name: dicts.setdefault(name, _FakeModalDict(name)),
    )

    async def scenario() -> None:
        seq_a = _make_sequence("sess-r", "req-retry:0", created_at=1000.0)
        seq_b = CapturedSequence(
            sequence_id="req-retry:0",
            session_id="sess-r",
            created_at=1001.0,
            prompt_tokens=seq_a.prompt_tokens,
            response_tokens=seq_a.response_tokens,
            temperature=seq_a.temperature,
            routed_experts=seq_a.routed_experts + 10,  # type: ignore[operator]
        )
        await store.write_sequence(seq_a)
        await store.write_sequence(seq_b)
        got = await store.read_sequence("sess-r", "req-retry:0")
        assert got is not None
        np.testing.assert_array_equal(got.routed_experts, seq_b.routed_experts)  # type: ignore[arg-type]
        # Distinct attempt IDs exist in the Dict, so attempt A's chunks cannot overwrite attempt B's.
        raw_dict = next(iter(dicts.values())).data
        route_keys = [k for k in raw_dict if k.startswith("chk:req-retry:0:")]
        assert len(route_keys) >= 2

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (OSError, RuntimeError),
        (ValueError, RequestRejected),
        (asyncio.CancelledError, asyncio.CancelledError),
    ],
)
def test_failed_rollout_write_preserves_previous_capture(
    failure: type[BaseException], expected: type[BaseException]
) -> None:
    handle = _FakeModalDict("session")
    store = ModalDictCaptureStore(app_id="ap-test", dict_factory=lambda _: handle)
    task = {
        "request_id": "r",
        "session_id": "s",
        "capture_plan": {"sampling_mask": True},
        "payload": {"prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]}},
    }

    def reply(token: int) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "output_token_logprobs": [[-0.1, token]],
                    "output_token_sampling_mask": [[token]],
                    "output_token_sampling_logprobs": [-0.1],
                }
            },
        )

    async def run() -> None:
        responses = iter([reply(5), reply(6)])
        transport = httpx.MockTransport(lambda _: next(responses))
        await sample_task(
            task, "https://rollout", capture_store=store, transport=transport
        )
        put = handle.put.aio

        async def fail_header(key: str, value: object) -> None:
            if key.startswith("hdr:"):
                raise failure("capture interrupted")
            await put(key, value)

        handle.put.aio = fail_header
        with pytest.raises(expected):
            await sample_task(
                task, "https://rollout", capture_store=store, transport=transport
            )
        capture = await store.read_sequence("s", "r:0")
        assert capture is not None and capture.sampling_mask_ids is not None
        assert (
            capture.response_tokens.tolist()
            == capture.sampling_mask_ids.tolist()
            == [5]
        )

    asyncio.run(run())
