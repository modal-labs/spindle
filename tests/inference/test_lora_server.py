import asyncio
import base64
import json
import shutil
from collections.abc import AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.lora_server import LoraMiddleware, create_app
from spindle.inference.sampling import sample_task
from spindle.inference.version_headers import (
    ACCEPT_VERSION_HEADERS_HEADER,
    ADAPTER_MISSING_HEADER,
    WEIGHT_VERSION_END_HEADER,
    WEIGHT_VERSION_START_HEADER,
)
from spindle.stability import InMemoryCaptureStore
from spindle.weight_sync.types import VersionRef


def _publish(tmp_path: Path, version: int) -> Path:
    source = tmp_path / f"source-{version}"
    source.mkdir()
    (source / "adapter_model.safetensors").write_bytes(f"v{version}".encode())
    (source / "adapter_config.json").write_text(
        json.dumps({"r": 8}),
        encoding="utf-8",
    )
    adapters = tmp_path / "bulletin"
    SnapshotBulletin(adapters).publish(VersionRef("model-a", version), source)
    return adapters


def test_server_resolves_exact_adapter_and_stamps_response(
    tmp_path: Path,
) -> None:
    adapters = _publish(tmp_path, 3)
    adapter = VersionRef("model-a", 3)

    def upstream(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            assert payload == {
                "lora_name": adapter.identity,
                "lora_path": str(adapters / adapter.identity),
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
        adapters,
        transport=httpx.MockTransport(upstream),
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


def test_server_uses_latest_adapter_satisfying_minimum(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 4)
    adapter = VersionRef("model-a", 4)

    def upstream(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            assert payload["lora_name"] == adapter.identity
            assert payload["lora_path"] == str(adapters / adapter.identity)
            return httpx.Response(200, json={"success": True})
        assert payload["lora_path"] == adapter.identity
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(
        adapters,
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


@pytest.mark.parametrize(
    "problem", ["missing", "empty_manifest", "wrong_ref", "truncated"]
)
def test_server_returns_retryable_conflict_for_an_incomplete_adapter(
    tmp_path: Path, problem: str
) -> None:
    if problem != "missing":
        directory = _publish(tmp_path, 2) / VersionRef("model-a", 2).identity
        manifest = directory / "snapshot.json"
        if problem == "empty_manifest":
            manifest.write_text('{"files": {}}')
        elif problem == "wrong_ref":
            data = json.loads(manifest.read_text())
            data["ref"] = "model-b/weight_v000002"
            manifest.write_text(json.dumps(data))
        else:
            (directory / "adapter_model.safetensors").write_bytes(b"")
    called = False

    def upstream(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    app = create_app(
        tmp_path / "bulletin",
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
    assert response.headers[ADAPTER_MISSING_HEADER] == "1"
    assert not called


def test_server_passes_base_model_requests_without_lora(tmp_path: Path) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "lora_path" not in payload
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(
        tmp_path / "bulletin",
        transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        response = client.post("/generate", json={"input_ids": [1]})

    assert response.status_code == 200
    assert response.json()["meta_info"] == {}


def test_server_registers_each_adapter_once(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 5)
    loads = 0

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal loads
        if request.url.path == "/load_lora_adapter":
            loads += 1
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(
        adapters,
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


def test_server_propagates_adapter_registration_failure(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 6)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        assert request.url.path == "/load_lora_adapter"
        return httpx.Response(400, json={"success": False, "error": "invalid adapter"})

    app = create_app(
        adapters,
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


def test_lost_load_acknowledgement_recovers_on_retry(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 6)
    ref = VersionRef("model-a", 6)
    path = str(adapters / ref.identity)

    async def scenario() -> None:
        loads = 0
        registered = False

        async def upstream(request: httpx.Request) -> httpx.Response:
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

        app = create_app(adapters, transport=httpx.MockTransport(upstream))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sampler"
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
    tmp_path: Path, registry_state: str
) -> None:
    adapters = _publish(tmp_path, 6)
    ref = VersionRef("model-a", 6)
    error = {"success": False, "error_message": "already loaded"}

    def upstream(request: httpx.Request) -> httpx.Response:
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

    app = create_app(adapters, transport=httpx.MockTransport(upstream))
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
    adapters = _publish(tmp_path, 3)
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

    app = create_app(adapters, transport=httpx.MockTransport(upstream))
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

    app = create_app(_publish(tmp_path, 3), transport=httpx.MockTransport(upstream))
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
            transport=httpx.MockTransport(upstream),
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sampler"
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


def test_cancelled_waiter_does_not_cancel_shared_adapter_registration(
    tmp_path: Path,
) -> None:
    adapters = _publish(tmp_path, 15)

    async def scenario() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        loads = 0

        async def upstream(request: httpx.Request) -> httpx.Response:
            nonlocal loads
            if request.url.path == "/load_lora_adapter":
                loads += 1
                entered.set()
                await release.wait()
            return httpx.Response(200, json={"meta_info": {}})

        app = create_app(adapters, transport=httpx.MockTransport(upstream))
        payload = {
            "input_ids": [1],
            "weight_run_id": "model-a",
            "weight_version": {"min_version": 15},
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sampler"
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
            assert not app.state.adapter_loads

    asyncio.run(scenario())


def test_openai_routes_resolve_the_adapter_and_stream_through(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 3)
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

    def upstream(request: httpx.Request) -> httpx.Response:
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

    app = create_app(adapters, transport=httpx.MockTransport(upstream))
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


def test_openai_stream_left_before_it_starts_aborts_the_generation(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        aborted = []

        async def events() -> AsyncIterator[bytes]:
            yield b"data: {}\n\n"
            await asyncio.Event().wait()

        def upstream(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/abort_request":
                aborted.append(json.loads(request.content)["rid"])
                return httpx.Response(200, json={})
            return httpx.Response(
                200, content=events(), headers={"content-type": "text/event-stream"}
            )

        app = create_app(
            tmp_path / "bulletin",
            transport=httpx.MockTransport(upstream),
        )
        body = json.dumps({"messages": [], "stream": True}).encode()
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive() -> dict:
            if messages:
                return messages.pop()
            await asyncio.Event().wait()

        async def send(message: MutableMapping) -> None:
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
            "server": ("sampler", 8000),
        }
        async with app.router.lifespan_context(app):
            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
            assert app.state.routing_requests == {}
        assert len(aborted) == 1 and aborted[0].startswith("spindle-")

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [200, 500])
@pytest.mark.parametrize("accept_headers", [False, True])
def test_only_workers_without_header_support_get_a_rewritten_body(
    tmp_path: Path, accept_headers: bool, status: int
) -> None:
    adapters = _publish(tmp_path, 5)
    raw_body = b'{ "meta_info": {} }'

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/load_lora_adapter":
            return httpx.Response(200, json={"success": True})
        return httpx.Response(
            status, content=raw_body, headers={"content-type": "application/json"}
        )

    app = create_app(adapters, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            headers={ACCEPT_VERSION_HEADERS_HEADER: "1"} if accept_headers else {},
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 5, "min_version": None},
            },
        )

    assert response.status_code == status
    stamps = {
        name: response.headers.get(name)
        for name in (WEIGHT_VERSION_START_HEADER, WEIGHT_VERSION_END_HEADER)
    }
    assert set(stamps.values()) == ({"5"} if status == 200 else {None})
    if status == 200 and not accept_headers:
        assert response.json()["meta_info"] == {
            "weight_version_start": 5,
            "weight_version_end": 5,
        }
    else:
        assert response.content == raw_body


def test_loaded_version_serves_after_its_files_are_withdrawn(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 5)
    loads = []

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/load_lora_adapter":
            loads.append(json.loads(request.content)["lora_name"])
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, json={"meta_info": {}})

    app = create_app(adapters, transport=httpx.MockTransport(upstream))
    exact = {
        "input_ids": [1],
        "weight_run_id": "model-a",
        "weight_version": {"exact_version": 5},
    }
    newer = {**exact, "weight_version": {"min_version": 6}}
    with TestClient(app) as client:
        assert client.post("/generate", json=exact).status_code == 200
        missing = client.post("/generate", json=newer)
        _publish(tmp_path, 6)
        assert client.post("/generate", json=newer).status_code == 200
        shutil.rmtree(adapters / "model-a/weight_v000005")
        assert client.post("/generate", json=exact).status_code == 200

    assert missing.status_code == 409
    assert missing.headers[ADAPTER_MISSING_HEADER] == "1"
    assert loads == ["model-a/weight_v000005", "model-a/weight_v000006"]


def test_version_withdrawn_while_loading_is_reported_missing(tmp_path: Path) -> None:
    adapters = _publish(tmp_path, 5)

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        (adapters / "model-a/weight_v000005/adapter_model.safetensors").unlink()
        return httpx.Response(400, json={"error_message": "no such file"})

    app = create_app(adapters, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 5},
            },
        )

    assert response.status_code == 409
    assert response.headers[ADAPTER_MISSING_HEADER] == "1"


@pytest.mark.parametrize("tokenizer", [True, False])
def test_middleware_adds_the_lora_routes_to_a_running_server(
    tmp_path: Path, tokenizer: bool
) -> None:
    adapters = _publish(tmp_path, 5)
    events: list[object] = []

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ready = "engine"
        yield
        events.append("engine stopped")

    host = FastAPI(lifespan=lifespan)

    @host.post("/load_lora_adapter")
    async def load(request: Request) -> dict:
        assert request.headers["authorization"] == "Bearer key"
        events.append((await request.json())["lora_name"])
        return {"success": True}

    @host.post("/generate")
    async def generate(request: Request) -> dict:
        return {"meta_info": {}, "ready": request.app.state.ready} | (
            await request.json()
        )

    @host.get("/health")
    async def health() -> str:
        return "ok"

    host.add_middleware(
        LoraMiddleware,
        host=host,
        adapters=adapters,
        tokenizer=tokenizer,
        admin_key="key",
    )
    with TestClient(host) as client:
        assert client.get("/health").json() == "ok"
        assert client.get("/routing-state").json()["active"] == 0
        warmup = client.post("/generate", json={"text": ["Hello"] * 2}).json()
        sampled = client.post(
            "/generate",
            json={
                "input_ids": [1],
                "weight_run_id": "model-a",
                "weight_version": {"exact_version": 5},
            },
        ).json()

    assert warmup["ready"] == "engine"
    if tokenizer:
        assert warmup["text"] == ["Hello", "Hello"]
    else:
        assert "text" not in warmup
        assert warmup["input_ids"] == [[0], [0]]
    assert sampled["lora_path"] == "model-a/weight_v000005"
    assert sampled["meta_info"]["weight_version_end"] == 5
    assert events == ["model-a/weight_v000005", "engine stopped"]


def test_rollout_captures_large_routes_through_the_server_once(tmp_path: Path) -> None:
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
        transport=httpx.MockTransport(upstream),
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
                "http://sampler",
                transport=httpx.ASGITransport(app=app),
                capture_store=store,
                retry_timeout=0,
            )
        assert result["sequences"] == [
            {"tokens": [42], "logprobs": [-0.1], "stop_reason": "stop"}
        ]
        assert "routed_experts" not in json.dumps(result)
        captured = await store.read_sequence("s", "r:0")
        assert captured is not None and captured.routed_experts is not None
        assert captured.routed_experts.shape == (rows, 64, 8)
        assert captured.routed_experts[-1, -1].tolist() == [1, 255] * 4
        assert captured.routed_experts_start_len == 1

    asyncio.run(run())
