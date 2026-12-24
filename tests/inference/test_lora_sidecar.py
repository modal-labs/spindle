import asyncio
import base64
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.lora_sidecar import (
    ACCEPT_VERSION_HEADERS_HEADER,
    MAX_INLINE_STAMP_BYTES,
    create_app,
)
from spindle.inference.sampling import sample_task
from spindle.stability import SGLANG_CAPTURE_META_KEYS, InMemoryCaptureStore
from spindle.weight_sync.types import VersionRef


def test_generation_concurrency_does_not_block_health_or_metrics(tmp_path):
    async def scenario():
        arrived = 0
        all_arrived = asyncio.Event()
        release = asyncio.Event()

        async def upstream(reader, writer):
            nonlocal arrived
            headers = await reader.readuntil(b"\r\n\r\n")
            for header in headers.split(b"\r\n")[1:]:
                if header.lower().startswith(b"content-length:"):
                    await reader.readexactly(int(header.split(b":", 1)[1]))
            if headers.startswith(b"POST /generate "):
                arrived += 1
                if arrived == 128:
                    all_arrived.set()
                await release.wait()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                b"Content-Length: 2\r\nConnection: close\r\n\r\n{}"
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        app = create_app(
            SnapshotBulletin(tmp_path / "bulletin"), f"http://127.0.0.1:{port}"
        )
        async with (
            server,
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            requests = [
                asyncio.create_task(client.post("/generate", json={"input_ids": [1]}))
                for _ in range(128)
            ]
            try:
                await asyncio.wait_for(all_arrived.wait(), 5)
                health = await asyncio.wait_for(client.get("/health"), 2)
                assert health.status_code == 200
                metrics = await asyncio.wait_for(client.get("/metrics"), 2)
                assert metrics.status_code == 200
            finally:
                release.set()
                responses = await asyncio.wait_for(asyncio.gather(*requests), 5)
                assert all(response.status_code == 200 for response in responses)

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [200, 503])
def test_metrics_preserves_prometheus_response_without_an_adapter(tmp_path, status):
    body = b"# TYPE sglang:num_running_reqs gauge\nsglang:num_running_reqs 3\n"
    content_type = "text/plain; version=0.0.4; charset=utf-8"

    def upstream(request):
        assert request.method == "GET"
        assert request.url.path == "/metrics"
        return httpx.Response(
            status, content=body, headers={"content-type": content_type}
        )

    app = create_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == status
    assert response.content == body
    assert response.headers["content-type"] == content_type


def test_metrics_returns_service_unavailable_when_engine_times_out(tmp_path):
    def upstream(request):
        raise httpx.ReadTimeout("engine unavailable", request=request)

    app = create_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 503


def _publish(tmp_path, version):
    source = tmp_path / f"source-{version}"
    source.mkdir()
    (source / "adapter_model.safetensors").write_bytes(f"v{version}".encode())
    (source / "adapter_config.json").write_text(
        json.dumps({"r": 8}),
        encoding="utf-8",
    )
    bulletin = SnapshotBulletin(tmp_path / "bulletin")
    bulletin.publish(VersionRef("model-a", version), source)
    return bulletin


@pytest.mark.parametrize("admin_key", [None, "internal-test-key"])
def test_sidecar_resolves_exact_adapter_and_stamps_response(
    tmp_path, admin_key
) -> None:
    bulletin = _publish(tmp_path, 3)
    adapter = VersionRef("model-a", 3)

    def upstream(request):
        assert request.headers.get("authorization") == (
            f"Bearer {admin_key}" if admin_key else None
        )
        payload = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            assert payload == {
                "lora_name": adapter.identity,
                "lora_path": str(bulletin.resolve(adapter)),
                "pinned": False,
            }
            return httpx.Response(200, json={"success": True})
        assert request.url.path == "/generate"
        assert payload["lora_path"] == adapter.identity
        assert payload["rid"].startswith("spindle-")
        assert "weight_run_id" not in payload
        assert "weight_version" not in payload
        return httpx.Response(200, json={"meta_info": {}, "text": "ok"})

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
        upstream_admin_key=admin_key,
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 3, "min_version": None},
            },
        )

    assert response.status_code == 200
    assert response.json()["meta_info"] == {
        "weight_version_start": 3,
        "weight_version_end": 3,
    }


def test_sidecar_uses_latest_adapter_satisfying_minimum(tmp_path) -> None:
    bulletin = _publish(tmp_path, 4)
    adapter = VersionRef("model-a", 4)

    def upstream(request):
        payload = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            assert payload["lora_name"] == adapter.identity
            assert payload["lora_path"] == str(bulletin.resolve(adapter))
            return httpx.Response(200, json={"success": True})
        assert payload["lora_path"] == adapter.identity
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": None, "min_version": 3},
            },
        )

    assert response.status_code == 200
    assert response.json()["meta_info"]["weight_version_start"] == 4


def test_sidecar_returns_retryable_conflict_when_adapter_is_missing(tmp_path) -> None:
    called = False

    def upstream(_request):
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    app = create_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 2, "min_version": None},
            },
        )

    assert response.status_code == 409
    assert not called


def test_sidecar_passes_base_model_requests_without_lora(tmp_path) -> None:
    def upstream(request):
        payload = json.loads(request.content)
        assert "lora_path" not in payload
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        response = client.post("/generate", json={"input_ids": [1]})

    assert response.status_code == 200
    assert response.json()["meta_info"] == {}


def test_sidecar_registers_each_adapter_once(tmp_path) -> None:
    bulletin = _publish(tmp_path, 5)
    loads = 0

    def upstream(request):
        nonlocal loads
        if request.url.path == "/load_lora_adapter":
            loads += 1
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    payload = {
        "input_ids": [1],
        "weight_run_id": "model-a",
        "weight_version": {"exact_version": 5, "min_version": None},
    }
    with TestClient(app) as client:
        assert client.post("/generate", json=payload).status_code == 200
        assert client.post("/generate", json=payload).status_code == 200

    assert loads == 1


def test_sidecar_propagates_adapter_registration_failure(tmp_path) -> None:
    bulletin = _publish(tmp_path, 6)

    def upstream(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        assert request.url.path == "/load_lora_adapter"
        return httpx.Response(400, json={"success": False, "error": "invalid adapter"})

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 6, "min_version": None},
            },
        )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid adapter"


def test_lost_load_acknowledgement_recovers_on_retry(tmp_path):
    bulletin = _publish(tmp_path, 6)
    ref = VersionRef("model-a", 6)
    path = str(bulletin.resolve(ref))

    async def scenario():
        loads = 0
        registered = False

        async def upstream(request):
            nonlocal loads, registered
            if request.url.path == "/load_lora_adapter":
                loads += 1
                if not registered:
                    registered = True
                    raise httpx.ReadError("load acknowledgement lost", request=request)
                return httpx.Response(
                    400,
                    json={"success": False, "error_message": "already loaded"},
                )
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200, json={"data": [{"id": ref.identity, "root": path}]}
                )
            assert registered
            assert json.loads(request.content)["lora_path"] == ref.identity
            return httpx.Response(200, json={"output_ids": [42], "meta_info": {}})

        app = create_app(
            bulletin, "http://sglang", transport=httpx.MockTransport(upstream)
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            payload = {
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 6},
            }
            with pytest.raises(httpx.ReadError):
                await client.post("/generate", json={**payload, "rid": "lost"})
            response = await client.post("/generate", json={**payload, "rid": "retry"})
            assert response.status_code == 200
            assert response.json()["output_ids"] == [42]
            assert response.json()["meta_info"]["weight_version_start"] == 6
            again = await client.post("/generate", json={**payload, "rid": "again"})
            assert again.json()["output_ids"] == [42]
            assert loads == 2

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "registry_state",
    ["absent", "wrong-path", "unavailable"],
)
def test_load_error_is_not_hidden_without_registry_confirmation(
    tmp_path, registry_state
):
    bulletin = _publish(tmp_path, 6)
    ref = VersionRef("model-a", 6)
    error = {"success": False, "error_message": "already loaded"}

    def upstream(request):
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(400, json=error)
        assert request.url.path == "/v1/models", "generation must not be attempted"
        if registry_state == "unavailable":
            return httpx.Response(503)
        models = {
            "absent": [],
            "wrong-path": [{"id": ref.identity, "root": "/another/checkpoint"}],
        }
        return httpx.Response(200, json={"data": models[registry_state]})

    app = create_app(bulletin, "http://sglang", transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 6},
            },
        )
        assert response.status_code == 400
        assert response.json() == error
        assert not app.state.registered_adapters


@pytest.mark.parametrize(
    "route, stream",
    [
        ("/generate", False),
        ("/generate", True),
        ("/v1/completions", False),
        ("/v1/completions", True),
        ("/v1/chat/completions", True),
    ],
)
def test_evicted_adapter_retries_the_saved_version(
    tmp_path: Path, route: str, stream: bool
) -> None:
    bulletin = _publish(tmp_path, 3)
    name = VersionRef("model-a", 3).identity
    state = "absent"
    message = f"Failed to implicitly load LoRA adapter {name}: missing weights"

    def events(event: dict) -> httpx.Response:
        async def chunks() -> AsyncIterator[bytes]:
            yield b"data: "
            yield json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n"

        return httpx.Response(
            200, content=chunks(), headers={"content-type": "text/event-stream"}
        )

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal state
        body = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            assert body["lora_name"] == name
            state = "loaded"
            return httpx.Response(200, json={"success": True})
        assert body["lora_path"] == name
        if state == "evicted":
            state = "absent"
            error = {"message": message}
            if stream and route != "/v1/completions":
                return events({"error": error})
            if route != "/generate":
                return httpx.Response(
                    400, json={"object": "error", **error, "code": 400}
                )
            return httpx.Response(400, json={"error": error})
        assert state == "loaded"
        if body.get("stream"):
            return events({"text": "saved"})
        return httpx.Response(200, json={"text": "saved"})

    app = create_app(bulletin, "http://sglang", transport=httpx.MockTransport(upstream))
    payload = {"weight_run_id": "model-a", "weight_version": {"exact_version": 3}}
    with TestClient(app) as client:
        assert client.post("/generate", json=payload).status_code == 200
        _publish(tmp_path, 4)
        state = "evicted"
        attempt = {**payload, "rid": "retry", "stream": stream}
        assert client.post(route, json=attempt).status_code == 503
        result = client.post(route, json=attempt)
        assert result.status_code == 200
        if stream:
            assert result.content == b'data: {"text": "saved"}\n\ndata: [DONE]\n\n'
        else:
            assert result.json()["text"] == "saved"
        assert client.get("/routing-state").json()["active"] == 0


@pytest.mark.parametrize(
    "managed, message",
    [
        (True, "invalid sampling parameters"),
        (
            True,
            "Failed to implicitly load LoRA adapter model-a/weight_v000030: missing",
        ),
        (
            False,
            "Failed to implicitly load LoRA adapter model-a/weight_v000003: missing",
        ),
    ],
)
def test_unrelated_rejections_pass_through(
    tmp_path: Path, managed: bool, message: str
) -> None:
    error = {"error": {"message": message}}

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        assert request.url.path == "/generate"
        return httpx.Response(400, json=error)

    app = create_app(
        _publish(tmp_path, 3), "http://sglang", transport=httpx.MockTransport(upstream)
    )
    payload = {"weight_run_id": "model-a"} if managed else {}
    with TestClient(app) as client:
        result = client.post("/generate", json=payload)
        assert result.status_code == 400
        assert result.json() == error


@pytest.mark.parametrize("during_unload", [False, True])
def test_late_failure_cannot_discard_a_repaired_adapter(
    tmp_path: Path, during_unload: bool
) -> None:
    name = VersionRef("model-a", 3).identity
    message = f"Failed to implicitly load LoRA adapter {name}: missing weights"
    waiting = asyncio.Event()
    release = asyncio.Event()
    unloading = asyncio.Event()
    resume = asyncio.Event()
    state = "absent"
    fail_unload = True

    async def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal state, fail_unload
        if request.url.path == "/load_lora_adapter":
            if state == "partial":
                return httpx.Response(
                    400,
                    json={
                        "success": False,
                        "error_message": f"LoRA adapter '{name}' has an incomplete unload. Retry the unload before loading it again.",
                    },
                )
            assert state == "absent"
            state = "loaded"
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/unload_lora_adapter":
            assert state == "partial" and json.loads(request.content) == {
                "lora_name": name
            }
            if fail_unload:
                fail_unload = False
                return httpx.Response(400, json={"success": False})
            unloading.set()
            await resume.wait()
            state = "absent"
            return httpx.Response(200, json={"success": True})
        assert request.url.path == "/generate"
        rid = json.loads(request.content)["rid"]
        if rid == "late":
            waiting.set()
            await release.wait()
            late_error = (
                f"Got LoRA adapter that has never been loaded: {name}\nAll loaded adapters: []"
                if during_unload
                else message
            )
            return httpx.Response(400, json={"error": {"message": late_error}})
        if rid == "evicted":
            state = "partial"
            return httpx.Response(400, json={"error": {"message": message}})
        assert state == "loaded"
        return httpx.Response(200, json={"text": "saved"})

    async def scenario() -> None:
        app = create_app(
            _publish(tmp_path, 3),
            "http://sglang",
            transport=httpx.MockTransport(upstream),
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
            asyncio.timeout(5),
        ):

            async def sample(rid: str) -> int:
                result = await client.post(
                    "/generate",
                    json={
                        "rid": rid,
                        "weight_run_id": "model-a",
                        "weight_version": {"exact_version": 3},
                    },
                )
                return result.status_code

            late = asyncio.create_task(sample("late"))
            await waiting.wait()
            assert await sample("evicted") == 503
            assert await sample("unload-failed") == 503
            cancelled = asyncio.create_task(sample("disconnect"))
            await unloading.wait()
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            resume.set()
            assert await sample("retry") == 200
            release.set()
            assert await late == 503
            assert await sample("after") == 200
            assert (await client.get("/routing-state")).json()["active"] == 0

    asyncio.run(scenario())


def test_volume_refresh_cannot_overlap_adapter_loading(tmp_path) -> None:
    bulletin = _publish(tmp_path, 7)

    async def scenario():
        loading = asyncio.Event()
        release = asyncio.Event()
        refreshes = []

        async def refresh():
            assert not loading.is_set(), "volume refreshed during SGLang file reads"
            refreshes.append(True)

        bulletin._refresh = refresh

        async def upstream(request):
            if request.url.path == "/load_lora_adapter":
                loading.set()
                await release.wait()
                loading.clear()
            return httpx.Response(200, json={"meta_info": {}})

        app = create_app(
            bulletin, "http://sglang", transport=httpx.MockTransport(upstream)
        )
        payload = {
            "input_ids": [1],
            "weight_run_id": "model-a",
            "weight_version": {"exact_version": 7},
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            first = asyncio.create_task(client.post("/generate", json=payload))
            await asyncio.wait_for(loading.wait(), 2)
            second = asyncio.create_task(
                client.post(
                    "/generate",
                    json={
                        **payload,
                        "weight_version": {"min_version": 7},
                    },
                )
            )
            await asyncio.sleep(0.05)
            assert len(refreshes) == 0
            release.set()
            results = await asyncio.wait_for(asyncio.gather(first, second), 2)
            assert all(result.status_code == 200 for result in results)
            assert len(refreshes) == 1

    asyncio.run(scenario())


def test_loaded_exact_version_bypasses_refresh_and_registration_lock(tmp_path) -> None:
    bulletin = _publish(tmp_path, 8)

    async def scenario():
        refreshes = []
        loads = []

        async def refresh():
            refreshes.append(True)

        bulletin._refresh = refresh

        def upstream(request):
            if request.url.path == "/load_lora_adapter":
                loads.append(True)
            return httpx.Response(200, json={"meta_info": {}})

        app = create_app(
            bulletin, "http://sglang", transport=httpx.MockTransport(upstream)
        )
        payload = {
            "input_ids": [1],
            "weight_run_id": "model-a",
            "weight_version": {"exact_version": 8},
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            assert (await client.post("/generate", json=payload)).status_code == 200
            async with app.state.adapter_lock:
                response = await asyncio.wait_for(
                    client.post("/generate", json=payload), 2
                )
            assert response.status_code == 200
            assert response.json()["meta_info"]["weight_version_start"] == 8
            assert len(refreshes) == 0
            assert len(loads) == 1
            payload["weight_version"] = {"min_version": 8}
            assert (await client.post("/generate", json=payload)).status_code == 200
            assert len(refreshes) == 1
            assert len(loads) == 1

    asyncio.run(scenario())


def test_latest_validates_each_version_once_and_observes_publications(
    tmp_path, monkeypatch
):
    bulletin = _publish(tmp_path, 8)
    resolved = []
    loaded = []
    original = bulletin.resolve

    def resolve(ref):
        resolved.append(ref.version)
        return original(ref)

    monkeypatch.setattr(bulletin, "resolve", resolve)

    def upstream(request):
        if request.url.path == "/load_lora_adapter":
            loaded.append(json.loads(request.content)["lora_name"])
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(bulletin, "http://sglang", transport=httpx.MockTransport(upstream))
    payload = {
        "input_ids": [1],
        "weight_run_id": "model-a",
        "weight_version": {"min_version": 8},
    }
    with TestClient(app) as client:
        for _ in range(3):
            response = client.post("/generate", json=payload)
            assert response.status_code == 200
            assert response.json()["meta_info"]["weight_version_start"] == 8
        _publish(tmp_path, 9)
        for _ in range(2):
            response = client.post("/generate", json=payload)
            assert response.json()["meta_info"]["weight_version_start"] == 9
        payload["weight_version"] = {"min_version": 10}
        assert client.post("/generate", json=payload).status_code == 409
    assert resolved == [8, 9]
    assert loaded == [VersionRef("model-a", v).identity for v in (8, 9)]


def test_concurrent_latest_requests_share_one_refresh(tmp_path):
    bulletin = _publish(tmp_path, 12)

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        refreshes = 0
        loads = 0

        async def refresh():
            nonlocal refreshes
            refreshes += 1
            entered.set()
            await release.wait()

        bulletin._refresh = refresh

        def upstream(request):
            nonlocal loads
            if request.url.path == "/load_lora_adapter":
                loads += 1
            return httpx.Response(200, json={"meta_info": {}})

        app = create_app(
            bulletin, "http://sglang", transport=httpx.MockTransport(upstream)
        )
        payload = {
            "input_ids": [1],
            "weight_run_id": "model-a",
            "weight_version": {"min_version": 12},
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            requests = [
                asyncio.create_task(client.post("/generate", json=payload))
                for _ in range(8)
            ]
            await asyncio.wait_for(entered.wait(), 1)
            await asyncio.sleep(0.01)
            release.set()
            responses = await asyncio.wait_for(asyncio.gather(*requests), 2)
            assert all(r.status_code == 200 for r in responses)
            assert refreshes == 1
            assert loads == 1
            # A later request still checks for a newer publication.
            _publish(tmp_path, 13)
            response = await client.post("/generate", json=payload)
            assert response.json()["meta_info"]["weight_version_start"] == 13
            assert refreshes == 2

    asyncio.run(scenario())


def test_cancelled_waiter_does_not_cancel_shared_adapter_registration(tmp_path):
    bulletin = _publish(tmp_path, 15)

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        loads = 0

        async def upstream(request):
            nonlocal loads
            if request.url.path == "/load_lora_adapter":
                loads += 1
                entered.set()
                await release.wait()
            return httpx.Response(200, json={"meta_info": {}})

        app = create_app(
            bulletin, "http://sglang", transport=httpx.MockTransport(upstream)
        )
        payload = {
            "input_ids": [1],
            "weight_run_id": "model-a",
            "weight_version": {"min_version": 15},
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            first = asyncio.create_task(client.post("/generate", json=payload))
            await asyncio.wait_for(entered.wait(), 1)
            second = asyncio.create_task(client.post("/generate", json=payload))
            await asyncio.sleep(0.01)
            first.cancel()
            try:
                await first
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("expected cancelled request")
            assert not second.done()
            release.set()
            assert (await asyncio.wait_for(second, 1)).status_code == 200
            assert loads == 1
            assert not app.state.adapter_resolutions

    asyncio.run(scenario())


def test_shared_resolution_failure_is_retryable_and_minimums_are_distinct(tmp_path):
    bulletin = _publish(tmp_path, 16)

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def refresh():
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await release.wait()
                raise RuntimeError("refresh failed")

        bulletin._refresh = refresh
        app = create_app(
            bulletin,
            "http://sglang",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"meta_info": {}})
            ),
        )
        payload = {
            "input_ids": [1],
            "weight_run_id": "model-a",
            "weight_version": {"min_version": 16},
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
        ):
            first = asyncio.create_task(client.post("/generate", json=payload))
            await asyncio.wait_for(entered.wait(), 1)
            second = asyncio.create_task(client.post("/generate", json=payload))
            await asyncio.sleep(0.01)
            release.set()
            results = await asyncio.gather(first, second, return_exceptions=True)
            assert all(isinstance(r, RuntimeError) for r in results)
            assert calls == 1
            assert not app.state.adapter_resolutions
            current, future = await asyncio.gather(
                client.post("/generate", json=payload),
                client.post(
                    "/generate",
                    json={**payload, "weight_version": {"min_version": 17}},
                ),
            )
            assert current.status_code == 200
            assert future.status_code == 409
            assert calls == 3

    asyncio.run(scenario())


def test_exact_version_refreshes_only_when_snapshot_is_missing(tmp_path):
    bulletin = SnapshotBulletin(tmp_path / "bulletin")
    refreshes = []

    def refresh():
        refreshes.append(True)
        _publish(tmp_path, 21)

    bulletin._refresh = refresh
    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"meta_info": {}})
        ),
    )
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(
                "/generate",
                json={
                    "input_ids": [1],
                    "weight_run_id": "model-a",
                    "weight_version": {"exact_version": 21},
                },
            )
            assert response.status_code == 200
            assert response.json()["meta_info"]["weight_version_start"] == 21
    assert refreshes == [True]


def test_openai_routes_resolve_the_adapter_and_stream_through(tmp_path) -> None:
    bulletin = _publish(tmp_path, 3)
    adapter = VersionRef("model-a", 3)
    forwarded = []
    late_error = json.dumps(
        {
            "error": {
                "message": f"Failed to implicitly load LoRA adapter {adapter.identity}: missing"
            }
        }
    )
    stream = f'data: {{"choices": []}}\n\ndata: {late_error}\n\n'

    def upstream(request):
        payload = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        forwarded.append((request.url.path, payload))
        if payload.get("stream"):

            async def events() -> AsyncIterator[bytes]:
                yield stream.encode()
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                200, content=events(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json={"choices": [{"text": "ok"}]})

    app = create_app(bulletin, "http://sglang", transport=httpx.MockTransport(upstream))
    request = {
        "model": "default",
        "weight_run_id": "model-a",
        "weight_version": {"exact_version": 3, "min_version": None},
    }
    with TestClient(app) as client:
        completed = client.post("/v1/completions", json={**request, "prompt": "Hi"})
        streamed = client.post(
            "/v1/chat/completions",
            json={
                **request,
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        assert client.get("/routing-state").json()["active"] == 0

    assert completed.json() == {"choices": [{"text": "ok"}]}
    assert streamed.text == stream + "data: [DONE]\n\n"
    assert [path for path, _ in forwarded] == [
        "/v1/completions",
        "/v1/chat/completions",
    ]
    for _, payload in forwarded:
        assert payload["lora_path"] == adapter.identity
        assert payload["rid"].startswith("spindle-")
        assert "weight_run_id" not in payload
        assert "weight_version" not in payload


def test_openai_stream_left_before_it_starts_aborts_the_generation(tmp_path) -> None:
    async def scenario():
        aborted = []

        async def events():
            yield b"data: {}\n\n"
            await asyncio.Event().wait()

        def upstream(request):
            if request.url.path == "/abort_request":
                aborted.append(json.loads(request.content)["rid"])
                return httpx.Response(200, json={})
            return httpx.Response(
                200, content=events(), headers={"content-type": "text/event-stream"}
            )

        app = create_app(
            SnapshotBulletin(tmp_path / "bulletin"),
            "http://sglang",
            transport=httpx.MockTransport(upstream),
        )
        body = json.dumps({"messages": [], "stream": True}).encode()
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop()
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.start":
                raise OSError("client disconnected")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("client", 1),
            "server": ("sidecar", 8000),
        }
        async with app.router.lifespan_context(app):
            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
            assert app.state.routing_requests == {}
        assert len(aborted) == 1 and aborted[0].startswith("spindle-")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "oversized, accept_headers, status",
    [
        (False, False, 200),
        (False, True, 200),
        (True, False, 200),
        (True, True, 200),
        (True, False, 500),
        (True, True, 500),
    ],
)
def test_sidecar_weight_version_at_inline_limit(
    tmp_path, oversized, accept_headers, status
) -> None:
    bulletin = _publish(tmp_path, 5)
    size = MAX_INLINE_STAMP_BYTES + int(oversized)
    raw_body = b'{ "meta_info": {} }'.ljust(size)
    expect_passthrough = status != 200 or (oversized and accept_headers)

    def upstream(request):
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        response = httpx.Response(
            status, content=raw_body, headers={"content-type": "application/json"}
        )
        if expect_passthrough:
            response.json = lambda: pytest.fail(
                "sidecar parsed a pass-through response"
            )
        return response

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
    )
    headers = {ACCEPT_VERSION_HEADERS_HEADER: "1"} if accept_headers else {}
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            headers=headers,
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 5, "min_version": None},
            },
        )

    assert response.status_code == status
    if status == 500:
        assert response.content == raw_body
        assert "x-spindle-weight-version-start" not in response.headers
        assert "x-spindle-weight-version-end" not in response.headers
        return
    assert response.headers["x-spindle-weight-version-start"] == "5"
    assert response.headers["x-spindle-weight-version-end"] == "5"
    if expect_passthrough:
        assert response.content == raw_body
    else:
        assert response.json()["meta_info"]["weight_version_start"] == 5
        assert response.json()["meta_info"]["weight_version_end"] == 5


@pytest.mark.parametrize("with_lora", [False, True])
def test_legacy_worker_sidecar_capture(tmp_path: Path, with_lora: bool) -> None:
    bulletin = _publish(tmp_path, 5)
    store = InMemoryCaptureStore()

    def upstream(request):
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "output_token_logprobs": [[-0.1, 42], [-0.2, 43]],
                    "routed_experts": "AQIDBA==",
                    "routed_experts_dtype": "uint8",
                },
                "text": "A" * MAX_INLINE_STAMP_BYTES,
            },
        )

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
        capture_store=store,
        capture_num_layers=1,
        capture_experts_per_token=2,
    )
    payload = {
        "input_ids": [1],
        "_spindle_capture": {
            "session_id": "sess-1",
            "sequence_id": "req-1:0",
            "plan": {"routed_experts": True},
            "temperature": 1.0,
        },
    }
    if with_lora:
        payload["weight_run_id"] = "model-a"
        payload["weight_version"] = {"exact_version": 5, "min_version": None}

    with TestClient(app) as client:
        response = client.post(
            "/generate", json=payload, headers={ACCEPT_VERSION_HEADERS_HEADER: "1"}
        )

    assert response.status_code == 200
    body = response.json()
    assert "routed_experts" not in body["meta_info"]
    if with_lora:
        assert response.headers["x-spindle-weight-version-start"] == "5"
        assert body["meta_info"]["weight_version_start"] == 5
    captured = asyncio.run(store.read_sequence("sess-1", "req-1:0"))
    assert captured is not None
    assert captured.routed_experts is not None
    assert captured.routed_experts.tolist() == [[[1, 2]], [[3, 4]]]


@pytest.mark.parametrize("finish_reason", ["abort", {"type": "abort"}])
def test_sidecar_skips_capture_on_aborted_generation(tmp_path, finish_reason) -> None:
    bulletin = _publish(tmp_path, 5)
    store = InMemoryCaptureStore()

    def upstream(_request):
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "finish_reason": finish_reason,
                    "output_token_logprobs": [[-0.1, 42]],
                    "routed_experts": "not-base64!" * 1024,
                    "routed_experts_dtype": "uint8",
                    "routed_experts_num_layers": 2,
                    "routed_experts_per_token": 4,
                    "output_token_sampling_mask": [[42, 43]],
                    "output_token_sampling_logprobs": [[-0.1, -2.3]],
                },
                "text": "",
            },
        )

    app = create_app(
        bulletin,
        "http://sglang",
        transport=httpx.MockTransport(upstream),
        capture_store=store,
        capture_num_layers=2,
        capture_experts_per_token=4,
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1, 2],
                "_spindle_capture": {
                    "session_id": "sess-1",
                    "sequence_id": "req-abort:0",
                    "plan": {
                        "routed_experts": True,
                        "sampling_mask": True,
                        "sampling_probabilities": True,
                    },
                    "temperature": 1.0,
                },
            },
        )

    assert response.status_code == 200
    meta = response.json()["meta_info"]
    assert meta["finish_reason"] == finish_reason
    assert meta["output_token_logprobs"] == [[-0.1, 42]]
    for key in SGLANG_CAPTURE_META_KEYS:
        assert key not in meta
    assert asyncio.run(store.read_sequence("sess-1", "req-abort:0")) is None


def test_rollout_captures_large_routes_through_sidecar_once(tmp_path: Path) -> None:
    legacy_store = InMemoryCaptureStore()
    store = InMemoryCaptureStore()
    rows = 4096
    routes = base64.b64encode(b"\x01\xff" * (rows * 64 * 4)).decode()

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        body = json.loads(request.content)
        assert body["return_routed_experts"] is True
        assert body["routed_experts_start_len"] == 1
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "output_token_logprobs": [[-0.1, 42]],
                    "routed_experts": routes,
                    "routed_experts_dtype": "uint8",
                    "routed_experts_num_layers": 64,
                    "routed_experts_per_token": 8,
                }
            },
        )

    app = create_app(
        _publish(tmp_path, 5),
        "http://sglang",
        transport=httpx.MockTransport(upstream),
        capture_store=legacy_store,
    )

    async def run() -> None:
        chunk = {"type": "encoded_text", "tokens": [1] * (rows + 1)}
        async with app.router.lifespan_context(app):
            result = await sample_task(
                {
                    "session_id": "s",
                    "request_id": "r",
                    "model_id": "model-a",
                    "publish_version": 5,
                    "capture_plan": {
                        "routed_experts": True,
                        "routed_experts_start_len": 1,
                    },
                    "payload": {"prompt": {"chunks": [chunk]}},
                },
                "http://sidecar",
                transport=httpx.ASGITransport(app=app),
                capture_store=store,
                retry_timeout=0,
            )
        assert result["sequences"] == [
            {"tokens": [42], "logprobs": [-0.1], "stop_reason": "stop"}
        ]
        assert "routed_experts" not in json.dumps(result)
        assert await legacy_store.read_sequence("s", "r:0") is None
        captured = await store.read_sequence("s", "r:0")
        assert captured is not None and captured.routed_experts is not None
        assert captured.routed_experts.shape == (rows, 64, 8)
        assert captured.routed_experts[-1, -1].tolist() == [1, 255] * 4
        assert captured.routed_experts_start_len == 1

    asyncio.run(run())
