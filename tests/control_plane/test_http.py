import asyncio
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import tinker
import zstandard
from safetensors.numpy import save
from stitch.types import VersionRef
from tinker.cli.commands import checkpoint as tinker_checkpoint
from tinker.proto.response_conv import deserialize_forward_backward_output

import spindle
from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.control_plane import http as control_http
from spindle.control_plane.archive_download import (
    ARCHIVE_ROUTE,
    archive_download_app,
    signed_archive,
)
from spindle.control_plane.records import SamplerArtifactRecord
from spindle.control_plane.service import FutureResolution, FutureResolutionStatus
from spindle.inference.bulletin import SnapshotBulletin
from spindle.proto import tinker_public_pb2
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
)
from spindle.providers.modal.checkpoint_storage import ModalCheckpointStorage
from spindle.providers.modal.sampler_storage import ModalSamplerStorage
from tests.support import EchoExecutor, serve

BASE_MODEL = "Qwen/Qwen3-8B"
DEFINITION = "qwen3_8b"
DEFINITIONS = (
    SimpleNamespace(
        definition_id=DEFINITION,
        name=DEFINITION,
        model=BASE_MODEL,
        weights_repo=BASE_MODEL,
        parameterization="lora",
        max_context_length=16_384,
    ),
    SimpleNamespace(
        definition_id=f"{DEFINITION}_full",
        name=f"{DEFINITION}_full",
        model=BASE_MODEL,
        weights_repo=BASE_MODEL,
        parameterization="full",
        max_context_length=65_536,
    ),
)


def http_client(api_key: str | None = "tml-test") -> httpx.AsyncClient:
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        LocalEnginePlatform(DEFINITION, EchoExecutor),
    )
    app = create_control_plane_app(
        plane,
        DEFINITIONS,
        api_key="tml-test",
        retrieve_window=1.0,
    )
    headers = {"X-API-Key": api_key} if api_key is not None else {}
    return httpx.AsyncClient(
        base_url="http://control-plane",
        headers=headers,
        transport=httpx.ASGITransport(app=app),
    )


async def created_model(
    client: httpx.AsyncClient, base_model: str = BASE_MODEL
) -> tuple[str, str]:
    created = await client.post(
        "/api/v1/create_session",
        json={"tags": [], "user_metadata": None, "sdk_version": "0.5.0"},
    )
    session_id = created.json()["session_id"]
    response = await client.post(
        "/api/v1/create_model",
        json={
            "session_id": session_id,
            "model_seq_id": 0,
            "base_model": base_model,
            "lora_config": {"rank": 32},
        },
    )
    body = response.json()
    creation = await client.post(
        "/api/v1/retrieve_future",
        json={"request_id": body["request_id"]},
    )
    assert creation.json() == {
        "type": "create_model",
        "model_id": body["model_id"],
    }
    return session_id, body["model_id"]


def test_training_round_trip_over_http() -> None:
    async def run() -> None:
        client = http_client()
        _, model_id = await created_model(client)

        submitted = await client.post(
            "/api/v1/forward_backward",
            json={
                "model_id": model_id,
                "seq_id": 1,
                "forward_backward_input": {
                    "data": [
                        {
                            "model_input": {"chunks": [{"tokens": [1, 2]}]},
                            "loss_fn_inputs": {},
                        }
                    ],
                    "loss_fn": "cross_entropy",
                },
            },
        )
        request_id = submitted.json()["request_id"]

        retrieved = await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": request_id},
        )
        assert retrieved.status_code == 200
        result = retrieved.json()
        assert result["kind"] == "forward_backward"
        assert result["payload"] == {
            "data": [
                {
                    "loss_fn_inputs": {},
                    "model_input": {"chunks": [{"tokens": [1, 2]}]},
                }
            ],
            "loss_fn": "cross_entropy",
        }
        await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("path", "body"),
    (
        (
            "/api/v1/optim_step",
            {
                "seq_id": 1,
                "optimizer_params": {"type": "dimuon", "learning_rate": 1e-3},
            },
        ),
        (
            "/api/v1/save_weights_for_sampler",
            {"seq_id": 1, "path": "invalid/name"},
        ),
        (
            "/api/v1/load_weights",
            {"seq_id": 1, "path": "tinker://run/sampler_weights/checkpoint"},
        ),
        (
            "/api/v1/load_weights",
            {
                "seq_id": 1,
                "path": "tinker://run/weights/checkpoint",
                "weights_access_token": "token",
            },
        ),
        (
            "/api/v1/save_weights_for_sampler",
            {"seq_id": 1, "path": "checkpoint", "ttl_seconds": "invalid"},
        ),
        (
            "/api/v1/forward_backward",
            {
                "seq_id": 1,
                "forward_backward_input": {
                    "data": "invalid",
                    "loss_fn": "cross_entropy",
                },
            },
        ),
    ),
)
def test_rejected_operation_does_not_stall_model(path: str, body: dict) -> None:
    async def run() -> None:
        client = http_client()
        _, model_id = await created_model(client)
        rejected = await client.post(path, json={**body, "model_id": model_id})
        assert rejected.status_code == 400
        submitted = await client.post(
            "/api/v1/optim_step",
            json={"model_id": model_id, "seq_id": 2, "adam_params": {}},
        )
        resolved = await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": submitted.json()["request_id"]},
        )
        assert resolved.status_code == 200
        assert resolved.json()["kind"] == "optim_step"
        await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("compressed", [False, True])
def test_rejected_protobuf_operation_does_not_stall_model(compressed) -> None:
    async def run() -> None:
        client = http_client()
        _, model_id = await created_model(client)
        message = tinker_public_pb2.ForwardBackwardRequest(
            model_id=model_id,
            seq_id=1,
            loss_fn="cross_entropy",
        )
        message.data.add().model_input.add()
        body = message.SerializeToString()
        headers = {"Content-Type": "application/x-protobuf"}
        if compressed:
            body = zstandard.ZstdCompressor().compress(body)
            headers["Content-Encoding"] = "zstd"
        rejected = await client.post(
            "/api/v1/forward_backward",
            content=body,
            headers=headers,
        )
        assert rejected.status_code == 400
        submitted = await client.post(
            "/api/v1/optim_step",
            json={"model_id": model_id, "seq_id": 2, "adam_params": {}},
        )
        resolved = await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": submitted.json()["request_id"]},
        )
        assert resolved.status_code == 200
        assert resolved.json()["kind"] == "optim_step"
        await client.aclose()

    asyncio.run(run())


def test_pending_future_returns_try_again_408() -> None:
    async def run() -> None:
        client = http_client()
        _, model_id = await created_model(client)
        submitted = await client.post(
            "/api/v1/optim_step",
            json={"model_id": model_id, "seq_id": 2, "adam_params": {}},
        )
        request_id = submitted.json()["request_id"]
        retrieved = await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": request_id},
        )
        assert retrieved.status_code == 408
        assert retrieved.json() == {
            "type": "try_again",
            "request_id": request_id,
            "queue_state": "active",
        }
        await client.aclose()

    asyncio.run(run())


def test_service_endpoints(monkeypatch) -> None:
    monkeypatch.setenv("SPINDLE_COMMIT", "abc123")

    async def run() -> None:
        client = http_client()
        assert (await client.get("/api/v1/healthz")).json() == {"status": "ok"}
        capabilities = await client.get("/api/v1/get_server_capabilities")
        assert capabilities.json() == {
            "supported_models": [
                {
                    "model_name": BASE_MODEL,
                    "max_context_length": 16_384,
                    "trainable": True,
                    "sampleable": True,
                },
                {
                    "model_name": DEFINITION,
                    "max_context_length": 16_384,
                    "trainable": True,
                    "sampleable": True,
                },
                {
                    "model_name": f"{DEFINITION}_full",
                    "max_context_length": 65_536,
                    "trainable": True,
                    "sampleable": True,
                },
            ],
            "spindle_version": spindle.__version__,
            "spindle_commit": "abc123",
        }
        config = await client.post("/api/v1/client/config", json={})
        assert config.json()["use_pyqwest_transport"] is True
        telemetry = await client.post("/api/v1/telemetry", json={})
        assert telemetry.json() == {"status": "accepted"}
        await client.aclose()

    asyncio.run(run())


def test_model_info_and_unload() -> None:
    async def run() -> None:
        client = http_client()
        _, model_id = await created_model(client)

        info = await client.post("/api/v1/get_info", json={"model_id": model_id})
        body = info.json()
        assert body["model_id"] == model_id
        assert body["model_data"]["model_name"] == BASE_MODEL
        assert body["is_lora"] is True
        assert body["lora_rank"] == 32
        assert body["parameterization"] == {"type": "lora"}

        unloaded = await client.post(
            "/api/v1/unload_model",
            json={"model_id": model_id},
        )
        request_id = unloaded.json()["request_id"]
        retrieved = await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": request_id},
        )
        assert retrieved.json() == {
            "type": "unload_model",
            "model_id": model_id,
        }
        await client.aclose()

    asyncio.run(run())


def test_every_trainable_and_sampleable_model_accepts_training_and_sampling() -> None:
    async def run() -> None:
        client = http_client()
        listed = (await client.get("/api/v1/get_server_capabilities")).json()
        session_id = (await client.post("/api/v1/create_session", json={})).json()[
            "session_id"
        ]
        for seq, row in enumerate(listed["supported_models"]):
            assert row["trainable"] is True and row["sampleable"] is True
            trained = [
                await client.post(
                    "/api/v1/create_model",
                    json={
                        "session_id": session_id,
                        "model_seq_id": 2 * seq + offset,
                        "base_model": row["model_name"],
                        **parameterization,
                    },
                )
                for offset, parameterization in enumerate(
                    (
                        {"lora_config": {"rank": 32}},
                        {"parameterization": {"type": "full"}},
                    )
                )
            ]
            assert 200 in {response.status_code for response in trained}, row
            sampling = await client.post(
                "/api/v1/create_sampling_session",
                json={
                    "session_id": session_id,
                    "sampling_session_seq_id": seq,
                    "base_model": row["model_name"],
                },
            )
            assert sampling.status_code == 200, (row, sampling.text)
        await client.aclose()

    asyncio.run(run())


SHORT = SimpleNamespace(**{**vars(DEFINITIONS[0]), "definition_id": "short"})
LONG = SimpleNamespace(
    **{**vars(SHORT), "definition_id": "long", "max_context_length": 32_768}
)


def recipes_client(definition_id: str) -> tuple[ControlPlane, httpx.AsyncClient]:
    plane = ControlPlane(
        InMemoryKeyValueStore(), LocalEnginePlatform(definition_id, EchoExecutor)
    )
    app = create_control_plane_app(plane, (SHORT, LONG), retrieve_window=1.0)
    client = httpx.AsyncClient(
        base_url="http://test", transport=httpx.ASGITransport(app=app)
    )
    return plane, client


def test_every_listed_model_name_selects_its_recipe() -> None:
    async def run() -> None:
        _, client = recipes_client("long")
        listed = (await client.get("/api/v1/get_server_capabilities")).json()
        await client.aclose()
        expected_recipe = {BASE_MODEL: "long", "short": "short", "long": "long"}
        assert [row["model_name"] for row in listed["supported_models"]] == list(
            expected_recipe
        )
        for name, expected in expected_recipe.items():
            plane, client = recipes_client(expected)
            _, model_id = await created_model(client, name)
            assert (await plane.get_model(model_id)).engine_definition_id == expected
            await client.aclose()

    asyncio.run(run())


def test_adapter_sampled_by_model_name_keeps_its_recipe() -> None:
    async def run() -> None:
        plane, client = recipes_client("short")
        session_id, model_id = await created_model(client, "short")
        saved = await client.post(
            "/api/v1/save_weights_for_sampler",
            json={"model_id": model_id, "seq_id": 1, "path": "adapter"},
        )
        exported = await client.post(
            "/api/v1/retrieve_future", json={"request_id": saved.json()["request_id"]}
        )
        sampling = await client.post(
            "/api/v1/create_sampling_session",
            json={
                "session_id": session_id,
                "sampling_session_seq_id": 0,
                "base_model": BASE_MODEL,
                "model_path": exported.json()["path"],
            },
        )
        assert sampling.status_code == 200, sampling.text
        record = await plane.get_sampling_session(
            sampling.json()["sampling_session_id"]
        )
        assert record.engine_definition_id == "short"
        mismatch = await client.post(
            "/api/v1/create_sampling_session",
            json={
                "session_id": session_id,
                "sampling_session_seq_id": 1,
                "base_model": "long",
                "model_path": exported.json()["path"],
            },
        )
        assert mismatch.status_code == 400
        await client.aclose()

    asyncio.run(run())


def test_base_sampling_session_uses_longest_context_deployment() -> None:
    async def run() -> None:
        plane = ControlPlane(
            InMemoryKeyValueStore(),
            LocalEnginePlatform(DEFINITION, EchoExecutor),
        )
        app = create_control_plane_app(plane, DEFINITIONS, api_key=None)
        client = httpx.AsyncClient(
            base_url="http://control-plane",
            transport=httpx.ASGITransport(app=app),
        )
        session = await client.post("/api/v1/create_session", json={})
        created = await client.post(
            "/api/v1/create_sampling_session",
            json={
                "session_id": session.json()["session_id"],
                "sampling_session_seq_id": 0,
                "base_model": BASE_MODEL,
            },
        )
        stored = await plane.get_sampling_session(created.json()["sampling_session_id"])
        assert stored.engine_definition_id == f"{DEFINITION}_full"
        await client.aclose()

    asyncio.run(run())


def test_sample_endpoint_forwards_optional_cache_affinity_key() -> None:
    class CaptureControlPlane:
        def __init__(self) -> None:
            self.requests = []

        async def submit_sample(self, request):
            self.requests.append(request)
            return f"request-{len(self.requests)}"

    async def run() -> None:
        plane = CaptureControlPlane()
        app = create_control_plane_app(plane, DEFINITIONS, api_key=None)
        client = httpx.AsyncClient(
            base_url="http://control-plane",
            transport=httpx.ASGITransport(app=app),
        )
        base = {"sampling_session_id": "sample-a", "seq_id": 0}

        legacy = await client.post("/api/v1/asample", json=base)
        affinity = await client.post(
            "/api/v1/asample",
            json={**base, "seq_id": 1, "cache_affinity_key": "trajectory-a"},
        )
        invalid = await client.post(
            "/api/v1/asample",
            json={**base, "seq_id": 2, "cache_affinity_key": "   "},
        )

        assert legacy.status_code == 200
        assert "cache_affinity_key" not in plane.requests[0]
        assert affinity.status_code == 200
        assert plane.requests[1]["cache_affinity_key"] == "trajectory-a"
        assert invalid.status_code == 400
        assert len(plane.requests) == 2
        await client.aclose()

    asyncio.run(run())


def test_sample_endpoint_returns_one_sequence_id_per_requested_sample() -> None:
    class CaptureControlPlane:
        async def submit_sample(self, request):
            return "request-a"

    async def run() -> None:
        app = create_control_plane_app(CaptureControlPlane(), DEFINITIONS, api_key=None)
        client = httpx.AsyncClient(
            base_url="http://control-plane",
            transport=httpx.ASGITransport(app=app),
        )

        response = await client.post(
            "/api/v1/asample",
            json={"sampling_session_id": "sample-a", "seq_id": 0, "num_samples": 3},
        )

        assert response.json() == {
            "request_id": "request-a",
            "sample_sequence_ids": ["request-a:0", "request-a:1", "request-a:2"],
        }
        await client.aclose()

    asyncio.run(run())


def test_invalid_sample_options_are_rejected_before_submission() -> None:
    class CaptureControlPlane:
        def __init__(self):
            self.requests = []

        async def submit_sample(self, request):
            self.requests.append(request)
            return "request-a"

    async def run() -> None:
        plane = CaptureControlPlane()
        app = create_control_plane_app(plane, DEFINITIONS, api_key=None)
        client = httpx.AsyncClient(
            base_url="http://control-plane",
            transport=httpx.ASGITransport(app=app),
        )
        base = {
            "sampling_session_id": "sample-a",
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]},
        }

        rejected = await client.post(
            "/api/v1/asample", json={**base, "seq_id": 0, "prompt_alt_tokens_k": 2}
        )
        accepted = await client.post(
            "/api/v1/asample",
            json={
                **base,
                "seq_id": 1,
                "prompt_logprobs": True,
                "prompt_logprobs_last_n": 2,
            },
        )

        assert rejected.status_code == 400
        assert "prompt_alt_tokens_k" in rejected.json()["message"]
        assert accepted.status_code == 200
        assert len(plane.requests) == 1
        await client.aclose()

    asyncio.run(run())


def test_full_model_info_is_not_lora() -> None:
    async def run() -> None:
        client = http_client()
        session = await client.post("/api/v1/create_session", json={})
        created = await client.post(
            "/api/v1/create_model",
            json={
                "session_id": session.json()["session_id"],
                "model_seq_id": 0,
                "base_model": BASE_MODEL,
                "parameterization": {"type": "full"},
            },
        )
        model_id = created.json()["model_id"]
        await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": created.json()["request_id"]},
        )

        info = await client.post("/api/v1/get_info", json={"model_id": model_id})
        assert info.json()["is_lora"] is False
        assert info.json()["lora_rank"] is None
        assert info.json()["parameterization"] == {"type": "full"}
        await client.aclose()

    asyncio.run(run())


def test_errors_map_to_status_codes() -> None:
    async def run() -> None:
        client = http_client()
        session_id, _ = await created_model(client)

        missing = await client.post(
            "/api/v1/session_heartbeat",
            json={"session_id": "no-such-session"},
        )
        assert missing.status_code == 404

        unsupported = await client.post(
            "/api/v1/create_model",
            json={
                "session_id": session_id,
                "model_seq_id": 1,
                "base_model": "not-a-model",
            },
        )
        assert unsupported.status_code == 400

        invalid_full = await client.post(
            "/api/v1/create_model",
            json={
                "session_id": session_id,
                "model_seq_id": 2,
                "base_model": BASE_MODEL,
                "parameterization": {"type": "full"},
                "lora_config": {"rank": 32},
            },
        )
        assert invalid_full.status_code == 400
        assert invalid_full.json()["error"] == "invalid_request"
        assert "cannot both be provided" in invalid_full.json()["message"]

        dimuon = await client.post(
            "/api/v1/create_model",
            json={
                "session_id": session_id,
                "model_seq_id": 3,
                "base_model": BASE_MODEL,
                "lora_config": {"rank": 32},
                "optimizer_config": {"type": "dimuon", "version": 1},
            },
        )
        assert dimuon.status_code == 400
        assert dimuon.json()["error"] == "invalid_request"
        assert "optimizer family dimuon is not supported" in dimuon.json()["message"]

        adamw = await client.post(
            "/api/v1/create_model",
            json={
                "session_id": session_id,
                "model_seq_id": 4,
                "base_model": BASE_MODEL,
                "lora_config": {"rank": 32},
                "optimizer_config": {"type": "adamw"},
            },
        )
        assert adamw.status_code == 200
        await client.aclose()

    asyncio.run(run())


def test_bad_api_key_is_rejected() -> None:
    async def run() -> None:
        client = http_client(api_key="tml-wrong")
        response = await client.post("/api/v1/create_session", json={})
        assert response.status_code == 401
        assert response.json() == {"error": "unauthorized", "message": "unauthorized"}
        await client.aclose()

    asyncio.run(run())


def test_rollout_pool_config_is_full_only_and_validated() -> None:
    async def run() -> None:
        client = http_client()
        session_id, _ = await created_model(client)

        def create(seq: int, **body):
            return client.post(
                "/api/v1/create_model",
                json={
                    "session_id": session_id,
                    "model_seq_id": seq,
                    "base_model": BASE_MODEL,
                    **body,
                },
            )

        full = {"parameterization": {"type": "full"}}
        accepted = await create(
            1, **full, rollout={"min_containers": 2, "max_containers": 4}
        )
        assert accepted.status_code == 200
        lora = await create(2, lora_config={"rank": 8}, rollout={"max_containers": 4})
        assert lora.status_code == 400
        assert "only configurable for full" in lora.json()["message"]
        inverted = await create(
            3, **full, rollout={"min_containers": 4, "max_containers": 2}
        )
        assert inverted.status_code == 400
        assert inverted.json()["error"] == "invalid_request"
        unknown = await create(4, **full, rollout={"target_concurrency": 8})
        assert unknown.status_code == 400
        assert unknown.json()["error"] == "invalid_request"
        await client.aclose()

    asyncio.run(run())


def test_explicit_deployment_keeps_canonical_model_name() -> None:
    async def run():
        explicit = SimpleNamespace(
            definition_id="isolated",
            name="isolated",
            model=BASE_MODEL,
            weights_repo=f"{BASE_MODEL}-bf16",
            parameterization="lora",
            max_context_length=16384,
        )
        plane = ControlPlane(
            InMemoryKeyValueStore(), LocalEnginePlatform("isolated", EchoExecutor)
        )
        app = create_control_plane_app(
            plane, (*DEFINITIONS, explicit), retrieve_window=1.0
        )
        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.ASGITransport(app=app)
        ) as client:
            listed = (await client.get("/api/v1/spindle/deployments")).json()[
                "deployments"
            ]
            assert [row["definition_id"] for row in listed] == [
                d.definition_id for d in (*DEFINITIONS, explicit)
            ]
            assert listed[-1]["base_model"] == BASE_MODEL
            assert listed[-1]["weights_repo"] == f"{BASE_MODEL}-bf16"
            session = (
                await client.post(
                    "/api/v1/create_session", json={"tags": [], "sdk_version": "0.5.0"}
                )
            ).json()["session_id"]
            response = await client.post(
                "/api/v1/create_model",
                json={
                    "session_id": session,
                    "model_seq_id": 0,
                    "base_model": "isolated",
                    "lora_config": {"rank": 16},
                },
            )
            assert response.status_code == 200, response.text
            created = response.json()
            result = await client.post(
                "/api/v1/retrieve_future", json={"request_id": created["request_id"]}
            )
            assert result.json()["model_id"] == created["model_id"]
            info = await client.post(
                "/api/v1/get_info", json={"model_id": created["model_id"]}
            )
            assert info.json()["model_data"]["model_name"] == BASE_MODEL
            assert (
                await plane.get_model(created["model_id"])
            ).engine_definition_id == "isolated"
            sampling = await client.post(
                "/api/v1/create_sampling_session",
                json={
                    "session_id": session,
                    "sampling_session_seq_id": 0,
                    "base_model": "isolated",
                },
            )
            assert sampling.status_code == 200, sampling.text
            record = await plane.get_sampling_session(
                sampling.json()["sampling_session_id"]
            )
            assert record.base_model == BASE_MODEL
            assert record.engine_definition_id == "isolated"

    asyncio.run(run())


def test_result_timing_counts_actual_response_bytes(monkeypatch):
    result = {"logprobs": [-0.125] * 1000, "name": "数学", "id": 2**63 - 1}
    marks = []

    class Plane:
        async def retrieve(self, request_id, timeout):
            return FutureResolution(request_id, FutureResolutionStatus.COMPLETE, result)

    monkeypatch.setattr(control_http, "request_timing_enabled", lambda: True)
    monkeypatch.setattr(
        control_http, "mark", lambda name, **fields: marks.append((name, fields))
    )

    async def run():
        async with httpx.AsyncClient(
            base_url="http://frontend",
            transport=httpx.ASGITransport(
                app=create_control_plane_app(Plane(), DEFINITIONS)
            ),
        ) as client:
            response = await client.post(
                "/api/v1/retrieve_future", json={"request_id": "a:1"}
            )
            assert response.status_code == 200
            assert response.json() == result
            end = next(fields for name, fields in marks if name == "cp.retrieve.end")
            assert end["bytes"] == len(response.content)

    asyncio.run(run())


@pytest.mark.parametrize("accept_protobuf", [False, True])
@pytest.mark.parametrize("result_kind", ["forward", "checkpoint", "null", "list"])
def test_result_negotiation_constructs_one_response_before_timing(
    monkeypatch, accept_protobuf, result_kind
):
    forward_result = result_kind == "forward"
    result = (
        {
            "loss_fn_output_type": "ArrayRecord",
            "loss_fn_outputs": [
                {"logprobs": {"data": [-0.125, -0.5], "dtype": "float32", "shape": [2]}}
            ],
            "metrics": {"loss:sum": 0.625},
        }
        if forward_result
        else {
            "checkpoint": {"path": "tinker://model/weights/数学"},
            "null": None,
            "list": [1, 2],
        }[result_kind]
    )
    rendered = []
    marks = []

    class Plane:
        async def retrieve(self, request_id, timeout):
            return FutureResolution(request_id, FutureResolutionStatus.COMPLETE, result)

    class JsonResponse(control_http.JSONResponse):
        def render(self, content):
            body = super().render(content)
            rendered.append(body)
            return body

    class ProtoResponse(control_http.Response):
        def render(self, content):
            body = super().render(content)
            rendered.append(body)
            return body

    def mark(name, **fields):
        if name == "cp.retrieve.end":
            assert len(rendered) == 1
            marks.append(fields)

    monkeypatch.setattr(control_http, "JSONResponse", JsonResponse)
    monkeypatch.setattr(control_http, "Response", ProtoResponse)
    monkeypatch.setattr(control_http, "request_timing_enabled", lambda: True)
    monkeypatch.setattr(control_http, "mark", mark)

    async def run():
        async with httpx.AsyncClient(
            base_url="http://frontend",
            transport=httpx.ASGITransport(
                app=create_control_plane_app(Plane(), DEFINITIONS)
            ),
        ) as client:
            response = await client.post(
                "/api/v1/retrieve_future",
                json={"request_id": "a:1"},
                headers={
                    "Accept": "application/x-protobuf"
                    if accept_protobuf
                    else "application/json"
                },
            )
            assert response.status_code == 200
            if accept_protobuf and forward_result:
                assert response.headers["content-type"] == "application/x-protobuf"
                decoded = deserialize_forward_backward_output(response.content)
                assert decoded.metrics == result["metrics"]
                assert decoded.loss_fn_output_type == result["loss_fn_output_type"]
                assert decoded.loss_fn_outputs[0]["logprobs"].data == [-0.125, -0.5]
            else:
                assert response.headers["content-type"] == "application/json"
                assert response.json() == result
            assert rendered == [response.content]
            assert marks == [
                {
                    "request_id": "a:1",
                    "status": "complete",
                    "bytes": len(response.content),
                }
            ]

    asyncio.run(run())


def test_pending_future_with_a_reason_reports_a_starting_queue_state() -> None:
    async def run() -> None:
        plane = ControlPlane(
            InMemoryKeyValueStore(),
            LocalEnginePlatform(DEFINITION, EchoExecutor),
        )

        async def retrieve(request_id: str, timeout: float = 0.0) -> FutureResolution:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.PENDING,
                reason="starting a sampler for Qwen/Qwen3-4B (45s so far)",
            )

        plane.retrieve = retrieve
        app = create_control_plane_app(
            plane, DEFINITIONS, api_key="tml-test", retrieve_window=1.0
        )
        client = httpx.AsyncClient(
            base_url="http://control-plane",
            headers={"X-API-Key": "tml-test"},
            transport=httpx.ASGITransport(app=app),
        )
        retrieved = await client.post(
            "/api/v1/retrieve_future", json={"request_id": "sample-abc:0"}
        )
        assert retrieved.status_code == 408
        assert retrieved.json() == {
            "type": "try_again",
            "request_id": "sample-abc:0",
            "queue_state": "starting",
            "queue_state_reason": "starting a sampler for Qwen/Qwen3-4B (45s so far)",
        }
        await client.aclose()

    asyncio.run(run())


def test_billing_usage_says_when_usage_is_not_recorded() -> None:
    async def run() -> None:
        app = create_control_plane_app(object(), DEFINITIONS, api_key=None)
        async with httpx.AsyncClient(
            base_url="http://control-plane", transport=httpx.ASGITransport(app=app)
        ) as client:
            response = await client.get(
                "/api/v1/billing/usage/events",
                params={
                    "starting_on": "2026-11-06T14:00:00Z",
                    "ending_before": "2026-11-06T15:00:00Z",
                },
            )
        assert response.status_code == 404
        assert response.json()["message"] == "usage is not recorded here"

    asyncio.run(run())


class SlowSink:
    def __init__(self, error: Exception | None = None) -> None:
        self.reads = 0
        self.error = error
        self.release = threading.Event()

    def read(self, start: float, end: float) -> list:
        self.reads += 1
        self.release.wait(5)
        if self.error is not None:
            raise self.error
        return []

    def sessions(self, session_ids) -> dict:
        return {}


@pytest.mark.parametrize(
    ("error", "status", "reads"),
    [
        # A finished read also answers the later request.
        (None, 200, 1),
        # The SDK retries a 5xx for minutes, and a failed read isn't kept.
        (OSError("volume unavailable"), 424, 2),
    ],
)
def test_billing_reads_of_one_window_are_shared(error, status, reads) -> None:
    sink = SlowSink(error)
    window = {
        "starting_on": "2026-11-06T14:00:00Z",
        "ending_before": "2026-11-06T15:00:00Z",
    }

    async def run() -> list[int]:
        app = create_control_plane_app(
            object(), DEFINITIONS, api_key=None, usage_sink=sink
        )
        async with httpx.AsyncClient(
            base_url="http://control-plane", transport=httpx.ASGITransport(app=app)
        ) as client:
            requests = [
                asyncio.create_task(
                    client.get("/api/v1/billing/usage/events", params=window)
                )
                for _ in range(3)
            ]
            await asyncio.sleep(0.2)
            sink.release.set()
            responses = [*await asyncio.gather(*requests)]
            await asyncio.sleep(0)
            responses.append(
                await client.get("/api/v1/billing/usage/events", params=window)
            )
            return [response.status_code for response in responses]

    assert asyncio.run(run()) == [status] * 4
    assert sink.reads == reads


@pytest.mark.parametrize(
    ("usage_sink", "start", "status"),
    [
        (SlowSink(), "2026-11-06T14:30:00Z", 400),  # ValueError
        (None, "2026-11-06T14:00:00Z", 404),  # HTTPException
    ],
)
def test_error_responses_are_not_compressed_by_the_proxy(
    usage_sink, start, status
) -> None:
    # Compressed, a 400 loses Content-Length, and the Tinker SDK retries it for minutes.
    async def run() -> httpx.Response:
        app = create_control_plane_app(
            object(), DEFINITIONS, api_key=None, usage_sink=usage_sink
        )
        async with httpx.AsyncClient(
            base_url="http://control-plane", transport=httpx.ASGITransport(app=app)
        ) as client:
            return await client.get(
                "/api/v1/billing/usage/events",
                params={"starting_on": start, "ending_before": "2026-11-06T15:00:00Z"},
            )

    response = asyncio.run(run())
    assert response.status_code == status
    assert response.headers["content-encoding"] == "identity"
    assert int(response.headers["content-length"]) == len(response.content)


@pytest.mark.parametrize("sampler", [False, True], ids=["training", "named-sampler"])
def test_stock_sdk_checkpoint_archive(tmp_path: Path, sampler: bool) -> None:
    checkpoints = ModalCheckpointStorage(Mock(), str(tmp_path / "checkpoints"))
    bulletin = tmp_path / "bulletin"
    snapshots = ModalSamplerStorage(Mock(), str(bulletin))
    now = 1_800_000_000
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        LocalEnginePlatform(DEFINITION, EchoExecutor),
        clock=lambda: now,
        checkpoint_root=checkpoints.root,
        bulletin_root=str(bulletin),
        read_checkpoint_metadata=checkpoints.read_metadata,
        read_sampler_artifact=snapshots.read,
        list_checkpoints=checkpoints.list,
        delete_checkpoint=checkpoints.delete,
        owner="frontend-a",
        record_checkpoint_owner=checkpoints.record_owner,
        owns_checkpoint=checkpoints.owns,
        checkpoint_has_owner=checkpoints.has_any_owner,
    )
    key = "tml-archive-test"
    session = asyncio.run(plane.create_session())
    model = asyncio.run(
        plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={"base_model": BASE_MODEL},
        )
    ).model.model_id
    source = tmp_path / "checkpoints" / "save" / model
    source.mkdir(parents=True)
    metadata = {
        "schema_version": 1,
        "base_model": BASE_MODEL,
        "engine_definition_id": DEFINITION,
        "parameterization": {"type": "lora"},
        "lora_config": {"rank": 1},
    }
    (source / "metadata.json").write_text(json.dumps(metadata))
    config = json.dumps(
        {
            "peft_type": "LORA",
            "r": 1,
            "lora_alpha": 2,
            "target_modules": ["gate_proj"],
        }
    ).encode()
    tensor_a = "base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_A.weight"
    tensor_b = "base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_B.weight"
    weights = save(
        {
            tensor_a: np.array([[1, 2]], dtype=np.float32),
            tensor_b: np.array([[3], [4]], dtype=np.float32),
        }
    )
    (source / "adapter_config.json").write_bytes(config)
    (source / "adapter_model.safetensors").write_bytes(weights)
    (source / "optimizer.pt").write_bytes(b"training state")

    run, kind = model, "weights"
    if sampler:
        run, kind = f"{model}:train:0", "sampler_weights"
        board = SnapshotBulletin(bulletin)
        board.publish(VersionRef(model, 3), source)
        (source / "adapter_model.safetensors").write_bytes(b"new version")
        board.publish(VersionRef(model, 4), source)
        asyncio.run(
            snapshots.write(
                SamplerArtifactRecord(
                    model_path=f"tinker://{run}/{kind}/save",
                    model_id=model,
                    base_model=BASE_MODEL,
                    engine_definition_id=DEFINITION,
                    owner="frontend-a",
                    export_seq_id=1,
                    publish_version=3,
                    created_at=now,
                    expires_at=now + 60,
                )
            )
        )
    endpoint = f"/api/v1/training_runs/{run}/checkpoints/{kind}/save/archive"
    with serve(create_control_plane_app(plane, DEFINITIONS)) as unsigned:
        assert httpx.get(unsigned + endpoint).status_code == 403
    app = create_control_plane_app(plane, DEFINITIONS, api_key=key)
    with serve(app) as base:
        assert (
            httpx.get(base + endpoint, headers={"X-API-Key": "wrong"}).status_code
            == 401
        )
        sdk = tinker.ServiceClient(base_url=base, api_key=key).create_rest_client()
        if not hasattr(sdk, "get_checkpoint_archive_url_from_tinker_path"):
            pytest.skip("This SDK release does not expose archive downloads")
        ticket = sdk.get_checkpoint_archive_url_from_tinker_path(
            f"tinker://{run}/{kind}/save"
        ).result(timeout=30)
        assert ticket.expires.timestamp() == now + (60 if sampler else 900)
        assert httpx.get(ticket.url + "0").status_code == 403
        archive = tmp_path / "checkpoint.tar"
        tinker_checkpoint._download_checkpoint_archive(
            ticket.url, archive_path=archive, show_progress=False, format="json"
        )
        extracted = tmp_path / "extracted"
        tinker_checkpoint._safe_extract_tar(
            archive, extracted, show_progress=False, format="json"
        )
        assert {p.name: p.read_bytes() for p in extracted.iterdir()} == {
            "adapter_config.json": config,
            "adapter_model.safetensors": weights,
            "checkpoint_complete": b"",
        }
        head = httpx.head(ticket.url)
        assert head.status_code == 200 and not head.content
        assert int(head.headers["content-length"]) == archive.stat().st_size
        partial = httpx.get(ticket.url, headers={"Range": "bytes=501-520"})
        assert partial.status_code == 206
        assert (
            partial.headers["content-range"]
            == f"bytes 501-520/{archive.stat().st_size}"
        )
        assert partial.content == archive.read_bytes()[501:521]
        assert (
            httpx.get(ticket.url, headers={"Range": "bytes=999999-"}).status_code == 416
        )
        # A valid API key for another frontend cannot list, read, restore, delete, or export from shared volumes.
        other = ControlPlane(
            InMemoryKeyValueStore(),
            plane.engines,
            clock=lambda: now,
            checkpoint_root=checkpoints.root,
            read_checkpoint_metadata=checkpoints.read_metadata,
            read_sampler_artifact=snapshots.read,
            list_checkpoints=checkpoints.list,
            delete_checkpoint=checkpoints.delete,
            bulletin_root=str(bulletin),
            owner="frontend-b",
            record_checkpoint_owner=checkpoints.record_owner,
            owns_checkpoint=checkpoints.owns,
            checkpoint_has_owner=checkpoints.has_any_owner,
        )
        other_session = asyncio.run(other.create_session())
        other_model = asyncio.run(
            other.create_model(
                session_id=other_session.session_id,
                model_seq_id=0,
                definition_id=DEFINITION,
                spec={"base_model": BASE_MODEL},
            )
        ).model.model_id
        asyncio.run(other.retrieve(f"{other_model}:0"))
        other_headers = {"X-API-Key": "tml-other"}
        with serve(
            create_control_plane_app(other, DEFINITIONS, api_key="tml-other")
        ) as other_base:
            assert (
                httpx.get(
                    other_base + "/api/v1/training_runs", headers=other_headers
                ).json()["training_runs"]
                == []
            )
            assert (
                httpx.get(
                    other_base + f"/api/v1/training_runs/{model}", headers=other_headers
                ).status_code
                == 404
            )
            assert (
                httpx.get(
                    other_base + f"/api/v1/training_runs/{model}/checkpoints",
                    headers=other_headers,
                ).json()["checkpoints"]
                == []
            )
            assert (
                httpx.post(
                    other_base + "/api/v1/weights_info",
                    json={"tinker_path": f"tinker://{model}/weights/save"},
                    headers=other_headers,
                ).status_code
                == 404
            )
            assert (
                httpx.post(
                    other_base + "/api/v1/load_weights",
                    json={
                        "session_id": other_session.session_id,
                        "model_seq_id": 1,
                        "path": f"tinker://{model}/weights/save",
                    },
                    headers=other_headers,
                ).status_code
                == 404
            )
            assert (
                httpx.post(
                    other_base + "/api/v1/load_weights",
                    json={
                        "model_id": other_model,
                        "seq_id": 1,
                        "path": f"tinker://{model}/weights/save",
                    },
                    headers=other_headers,
                ).status_code
                == 404
            )
            assert (
                httpx.delete(
                    other_base
                    + f"/api/v1/training_runs/{model}/checkpoints/weights/save",
                    headers=other_headers,
                ).status_code
                == 404
            )
            assert source.exists()
            assert (
                httpx.get(other_base + endpoint, headers=other_headers).status_code
                == 404
            )
            if sampler:
                assert (
                    httpx.post(
                        other_base + "/api/v1/create_sampling_session",
                        json={
                            "session_id": other_session.session_id,
                            "sampling_session_seq_id": 0,
                            "model_path": f"tinker://{run}/{kind}/save",
                        },
                        headers=other_headers,
                    ).status_code
                    == 404
                )

        if not sampler:
            shutil.rmtree(source)
            source.mkdir()
            (source / "metadata.json").write_text(json.dumps(metadata))
            (source / "adapter_config.json").write_bytes(config)
            updated = save(
                {
                    tensor_a: np.array([[2, 3]], dtype=np.float32),
                    tensor_b: np.array([[4], [5]], dtype=np.float32),
                }
            )
            (source / "adapter_model.safetensors").write_bytes(updated)
            replacement = sdk.get_checkpoint_archive_url_from_tinker_path(
                f"tinker://{run}/{kind}/save"
            ).result(timeout=30)
            assert replacement.url != ticket.url
            assert httpx.get(ticket.url).status_code == 404
            assert updated in httpx.get(replacement.url).content
            sdk.delete_checkpoint_from_tinker_path(
                f"tinker://{run}/{kind}/save"
            ).result(timeout=30)
            assert httpx.get(replacement.url).status_code == 404
            assert (
                httpx.get(base + endpoint, headers={"X-API-Key": key}).status_code
                == 404
            )
        now = int(ticket.expires.timestamp())
        assert httpx.get(ticket.url).status_code == 410


def test_archive_download_rejects_symlink_swap_and_malformed_tokens(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        root = tmp_path / "checkpoints"
        archive_dir = root / "save" / "run" / ".spindle-archives"
        archive_dir.mkdir(parents=True)
        tar_path = archive_dir / "peft-pax-v2-abc.tar"
        tar_path.write_bytes(b"legitimate-tar")
        secret = tmp_path / "secret.txt"
        secret.write_bytes(b"TOP_SECRET_DATA")

        kv_gets = 0
        inner_kv = InMemoryKeyValueStore()

        class CountingKV(InMemoryKeyValueStore):
            async def get(self, key: str):
                nonlocal kv_gets
                kv_gets += 1
                return await inner_kv.get(key)

        ticket = await signed_archive(
            inner_kv, tar_path, expires=2_000_000_000, base_url="http://downloads"
        )
        token = ticket["url"].rsplit("/", 1)[1]
        app = archive_download_app(
            CountingKV, clock=lambda: 1_900_000_000.0, allowed_roots=(root,)
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://downloads"
        ) as client:
            # Malformed tokens are rejected before touching KV.
            for bad in ("nodot", ".deadbeef", "abc.short", f"abc.{'z' * 64}"):
                assert (await client.get(f"/{bad}")).status_code == 403
            assert kv_gets == 0

            # Valid file streams normally.
            ok = await client.get(f"/{token}")
            assert ok.status_code == 200 and ok.content == b"legitimate-tar"

            # Replacing the target file with a symlink fails with 404 (never serves secret).
            tar_path.unlink()
            tar_path.symlink_to(secret)
            swapped = await client.get(f"/{token}")
            assert swapped.status_code == 404
            assert b"TOP_SECRET_DATA" not in swapped.content

            # Replacing .spindle-archives with a symlinked directory also fails with 404.
            outside = tmp_path / "outside"
            outside.mkdir()
            (outside / tar_path.name).write_bytes(b"OUTSIDE_DATA")
            shutil.rmtree(archive_dir)
            archive_dir.symlink_to(outside)
            dir_swapped = await client.get(f"/{token}")
            assert dir_swapped.status_code == 404
            assert b"OUTSIDE_DATA" not in dir_swapped.content

            # Token pointing outside allowed_roots is rejected with 403.
            outside_archives = tmp_path / "other" / ".spindle-archives"
            outside_archives.mkdir(parents=True)
            outside_tar = outside_archives / "peft-pax-v2-xyz.tar"
            outside_tar.write_bytes(b"nope")
            outside_ticket = await signed_archive(
                inner_kv,
                outside_tar,
                expires=2_000_000_000,
                base_url="http://downloads",
            )
            outside_token = outside_ticket["url"].removeprefix(
                f"http://downloads{ARCHIVE_ROUTE}/"
            )
            assert (await client.get(f"/{outside_token}")).status_code == 403

    asyncio.run(run())


def test_archive_endpoint_rejects_incomplete_adapter_and_post_export_delete(
    tmp_path: Path,
) -> None:
    checkpoints = ModalCheckpointStorage(Mock(), str(tmp_path / "checkpoints"))
    now = 1_800_000_000
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        LocalEnginePlatform(DEFINITION, EchoExecutor),
        clock=lambda: now,
        checkpoint_root=checkpoints.root,
        read_checkpoint_metadata=checkpoints.read_metadata,
        list_checkpoints=checkpoints.list,
        delete_checkpoint=checkpoints.delete,
    )
    session = asyncio.run(plane.create_session())
    model = asyncio.run(
        plane.create_model(
            session_id=session.session_id,
            model_seq_id=0,
            definition_id=DEFINITION,
            spec={"base_model": BASE_MODEL},
        )
    ).model.model_id
    source = tmp_path / "checkpoints" / "save" / model
    source.mkdir(parents=True)
    (source / "metadata.json").write_text("{}")
    # Incomplete one-sided adapter (no lora_B, missing lora_alpha/target_modules) must be rejected.
    (source / "adapter_config.json").write_text('{"peft_type":"LORA","r":1}')
    (source / "adapter_model.safetensors").write_bytes(
        save(
            {"base_model.model.layer.lora_A.weight": np.ones((1, 2), dtype=np.float32)}
        )
    )
    key = "tml-archive-test"
    endpoint = f"/api/v1/training_runs/{model}/checkpoints/weights/save/archive"
    with serve(create_control_plane_app(plane, DEFINITIONS, api_key=key)) as base:
        rejected = httpx.get(base + endpoint, headers={"X-API-Key": key})
        assert rejected.status_code == 400

    # If the checkpoint disappears while export_archive is running, no download URL is signed.
    async def export_then_delete(_source) -> Path:
        shutil.rmtree(source)
        return source / ".spindle-archives" / "peft-pax-v2-orphan.tar"

    plane.export_archive = export_then_delete
    with serve(create_control_plane_app(plane, DEFINITIONS, api_key=key)) as base:
        missing = httpx.get(base + endpoint, headers={"X-API-Key": key})
        assert missing.status_code == 404
