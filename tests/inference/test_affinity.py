import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from spindle.inference.affinity import read_rank_count
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.full_sidecar import AffinityEngine
from spindle.inference.lora_sidecar import create_app
from spindle.inference.sampling import sample_task
from spindle.stability import InMemoryCaptureStore
from spindle.weight_sync.types import VersionRef


@pytest.mark.parametrize("kind", ["lora", "full"])
def test_retry_uses_the_destination_replica_ranks(tmp_path: Path, kind: str) -> None:
    def generate(ranks: int, body: dict) -> dict:
        if kind == "full":
            engine = AffinityEngine("http://sglang", ranks)
            engine.stamp_request(body, VersionRef("run", 7))
            assert body["extra_key"].startswith("wv7;run/")
            return body

        def echo(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=json.loads(request.content))

        app = create_app(
            SnapshotBulletin(tmp_path),
            "http://sglang",
            ranks=ranks,
            transport=httpx.MockTransport(echo),
        )
        with TestClient(app) as client:
            return client.post("/generate", json=body).json()

    body = {"input_ids": [1], "routing_key": "group"}
    wide = generate(4, body.copy())
    narrow = generate(2, body.copy())
    assert 2 <= wide["routed_dp_rank"] < 4
    assert 0 <= narrow["routed_dp_rank"] < 2
    assert "routed_dp_rank" not in generate(1, body.copy())
    assert "routed_dp_rank" not in generate(4, {"input_ids": [1]})
    assert generate(4, dict(body, routed_dp_rank=1))["routed_dp_rank"] == 1
    assert (
        generate(4, dict(body, routed_dp_rank=None))["routed_dp_rank"]
        == wide["routed_dp_rank"]
    )
    assert generate(4, dict(body, routed_dp_rank=-1))["routed_dp_rank"] == 3
    assert generate(1, dict(body, routed_dp_rank=-1))["routed_dp_rank"] == 0
    stale = generate(2, {"input_ids": [1], "routed_dp_rank": 3})
    assert stale["routed_dp_rank"] == 1


@pytest.mark.parametrize(
    ("settings", "ranks"),
    [
        ({"tp_size": 2, "dp_size": 2}, 2),
        (
            {
                "tp_size": 4,
                "dp_size": 1,
                "attn_dp_size": 4,
                "enable_dp_attention": True,
            },
            4,
        ),
        ({"tp_size": 4, "dp_size": 4, "enable_dp_attention": True}, 4),
    ],
)
def test_replica_reads_resolved_ranks(settings: dict, ranks: int) -> None:
    request = httpx.Request("GET", "http://sglang/server_info")
    response = httpx.Response(200, request=request, json=settings)
    with patch("httpx.get", return_value=response):
        assert read_rank_count("http://sglang") == ranks


@pytest.mark.parametrize("legacy_ranks", [1, 4])
def test_group_capture_keeps_rank_affinity_and_telemetry(
    tmp_path: Path, legacy_ranks: int
) -> None:
    events = []
    store = InMemoryCaptureStore()

    def upstream(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["routing_key"] == "group"
        rank = body["routed_dp_rank"]
        assert 0 <= rank < 2
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "dp_rank": rank,
                    "output_token_logprobs": [[-0.1, 5]],
                    "output_token_sampling_mask": [[5]],
                    "output_token_sampling_logprobs": [-0.1],
                }
            },
        )

    app = create_app(
        SnapshotBulletin(tmp_path),
        "http://sglang",
        ranks=2,
        transport=httpx.MockTransport(upstream),
    )

    async def check_wire(request: httpx.Request) -> None:
        body = json.loads(request.content)
        assert "_spindle_capture" not in body
        assert ("routed_dp_rank" in body) == (legacy_ranks > 1)
        assert body["return_sampling_mask"] is True

    async def run() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                event_hooks={"request": [check_wire]},
            ) as client,
        ):
            await sample_task(
                {
                    "request_id": "group",
                    "session_id": "s",
                    "capture_plan": {"sampling_mask": True},
                    "payload": {
                        "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]},
                        "num_samples": 2,
                    },
                },
                "http://sidecar",
                legacy_ranks=legacy_ranks,
                capture_store=store,
                client=client,
                on_event=events.append,
                retry_timeout=0,
            )
        for i in range(2):
            assert await store.read_sequence("s", f"group:{i}") is not None

    asyncio.run(run())
    ranks = [e["attrs"]["routed_dp_rank"] for e in events if e["ev"] == "span"]
    assert len(ranks) == 2 and ranks[0] == ranks[1]
