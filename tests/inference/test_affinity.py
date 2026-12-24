import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from stitch.types import VersionRef

from spindle.inference.affinity import read_rank_count
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.full_sidecar import AffinityEngine
from spindle.inference.lora_sidecar import create_app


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
