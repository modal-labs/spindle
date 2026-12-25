"""Resolve Tinker policy versions to LoRA adapters inside the SGLang HTTP server."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from spindle.startup_timing import timeline
from spindle.weight_sync.types import WEIGHT_PREFIX, VersionConstraint, VersionRef

from .bulletin import SnapshotBulletin
from .request_replay import RequestReplay
from .streaming import ClosingStreamingResponse, StreamingASGITransport
from .version_headers import (
    ACCEPT_VERSION_HEADERS_HEADER,
    ADAPTER_MISSING_HEADER,
    WEIGHT_VERSION_END_HEADER,
    WEIGHT_VERSION_START_HEADER,
)

ABORT_TIMEOUT_SECONDS = 2.0
ROUTING_CATALOG_PATH = Path("/tmp/spindle-routing-work.json")
ROUTING_CATALOG_REFRESH_SECONDS = 0.5
LORA_PATHS = frozenset(
    {"/generate", "/routing-state", "/v1/chat/completions", "/v1/completions"}
)


class AdapterNotStaged(LookupError):
    """Stitch has not copied this version to the replica, or has withdrawn it."""


class LoraMiddleware:
    """Serve LORA_PATHS from the LoRA server, and everything else from SGLang."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        host: ASGIApp,
        adapters: Path,
        tokenizer: bool = True,
        admin_key: str | None = None,
    ) -> None:
        async def engine(scope: Scope, receive: Receive, send: Send) -> None:
            # SGLang's handlers read their state from the outer application.
            await app({**scope, "app": host}, receive, send)

        self.engine = app
        self.lora = create_app(
            adapters,
            transport=StreamingASGITransport(engine),
            tokenizer=tokenizer,
            admin_key=admin_key,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            async with self.lora.router.lifespan_context(self.lora):
                await self.engine(scope, receive, send)
        elif scope["type"] == "http" and scope["path"] in LORA_PATHS:
            await self.lora(scope, receive, send)
        else:
            await self.engine(scope, receive, send)


def _routing_adapter(payload: dict) -> str:
    """Exact pins are known before load; other requests use the resolved path."""
    constraint = VersionConstraint.from_payload(payload)
    run_id = payload.get("weight_run_id")
    if run_id is not None and constraint.exact_version is not None:
        return VersionRef(str(run_id), constraint.exact_version).identity
    return payload.get("lora_path", "base")


def create_app(
    adapters: Path,
    *,
    transport: httpx.AsyncBaseTransport,
    tokenizer: bool = True,
    admin_key: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.client = httpx.AsyncClient(
            base_url="http://sglang",
            timeout=3000,
            trust_env=False,
            transport=transport,
            # Some SGLang releases check the key on calls from inside the server too.
            headers={"Authorization": f"Bearer {admin_key}"} if admin_key else {},
        )
        app.state.registered_adapters = {}
        app.state.adapter_loads = {}
        app.state.routing_requests = {}
        app.state.request_work = {}
        app.state.routing_catalog = {}
        app.state.routing_read_at = 0.0
        app.state.request_replay = RequestReplay()
        try:
            yield
        finally:
            await app.state.request_replay.aclose()
            pending = list(app.state.adapter_loads.values())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await app.state.client.aclose()

    app = FastAPI(lifespan=lifespan)

    @app.get("/routing-state")
    async def routing_state() -> dict[str, object]:
        now = time.monotonic()
        if now - app.state.routing_read_at > ROUTING_CATALOG_REFRESH_SECONDS:
            app.state.routing_read_at = now
            try:
                app.state.routing_catalog = json.loads(
                    await asyncio.to_thread(ROUTING_CATALOG_PATH.read_text)
                )
            except (OSError, ValueError):
                app.state.routing_catalog = {}
        snapshot = app.state.routing_catalog
        pending_adapters = sorted(set(app.state.routing_requests.values()))
        work = None
        if snapshot:
            rows = {
                row["rid"]: row
                for row in snapshot["requests"]
                if row["rid"] in app.state.routing_requests
            }
            rows.update(
                (rid, row)
                for rid, row in app.state.request_work.items()
                if rid not in rows
            )
            work = dict(
                age_seconds=time.time() - snapshot["timestamp"],
                prefixes=snapshot["prefixes"],
                cpu_adapters=snapshot["cpu_adapters"],
                gpu_adapters=snapshot["gpu_adapters"],
                request_ids=list(rows),
                pending_adapters=pending_adapters,
                prefill_tokens=sum(row["prefill_tokens"] for row in rows.values()),
                decode_tokens=sum(row["decode_tokens"] for row in rows.values()),
                snapshot_seconds=snapshot["snapshot_seconds"],
                cache_kind=snapshot["cache_kind"],
                running_requests=snapshot["running_requests"],
                waiting_requests=snapshot["waiting_requests"],
                kv_used_tokens=snapshot.get("kv_used_tokens", 0),
                kv_capacity_tokens=snapshot.get("kv_capacity_tokens", 0),
            )
        return {
            "replica": os.environ.get("MODAL_TASK_ID", "local"),
            "active": len(app.state.routing_requests),
            "adapters": dict(Counter(app.state.routing_requests.values())),
            "request_ids": list(app.state.routing_requests),
            "pending_adapters": pending_adapters,
            "cpu_adapters": snapshot.get("cpu_adapters", []),
            "age_seconds": time.time() - snapshot["timestamp"] if snapshot else None,
            "work": work,
        }

    @app.post("/generate")
    async def generate(request: Request) -> Response:
        payload = await request.json()
        if not tokenizer and isinstance(payload.get("text"), list):
            # Stitch warms engines up with text, which this SGLang would reject.
            payload["input_ids"] = [[0] for _ in payload.pop("text")]
        rid = payload.setdefault("rid", f"spindle-{uuid.uuid4().hex}")
        # Deduplicate scalar attempts. Preserve the existing batch-ID path;
        # its separate engine request IDs do not identify one shared attempt.
        replay_id = rid if isinstance(rid, str) else object()
        accept_version_headers = (
            request.headers.get(ACCEPT_VERSION_HEADERS_HEADER) == "1"
        )
        response = await app.state.request_replay.run(
            replay_id,
            await request.body(),
            lambda: generate_once(
                payload, accept_version_headers=accept_version_headers
            ),
            request.is_disconnected,
        )
        if response is None:
            response = Response(status_code=499)
        response.headers["x-spindle-replica"] = os.environ.get("MODAL_TASK_ID", "local")
        return response

    def remember_request(payload: dict, adapter: str | None = None) -> None:
        rid = payload.get("rid")
        if not isinstance(rid, str):
            return
        if adapter is None:
            adapter = _routing_adapter(payload)
        app.state.routing_requests[rid] = adapter
        work = app.state.request_work.get(rid)
        if work is None:
            sampling = payload.get("sampling_params") or {}
            prompt = payload.get("input_ids", payload.get("prompt"))
            app.state.request_work[rid] = dict(
                rid=rid,
                adapter=adapter,
                prefill_tokens=len(prompt) if isinstance(prompt, list) else 0,
                decode_tokens=sampling.get(
                    "max_new_tokens",
                    payload.get("max_tokens")
                    or payload.get("max_completion_tokens")
                    or 1,
                ),
            )
        else:
            work["adapter"] = adapter

    async def generate_once(
        payload: dict, *, accept_version_headers: bool = False
    ) -> Response:
        rid = payload["rid"]
        remember_request(payload)
        try:
            return await generate_response(
                payload, accept_version_headers=accept_version_headers
            )
        finally:
            forget_request(rid)

    def forget_request(rid: object) -> None:
        if isinstance(rid, str):
            app.state.routing_requests.pop(rid, None)
            app.state.request_work.pop(rid, None)

    async def resolve_adapter(payload: dict) -> VersionRef | Response | None:
        run_id = payload.pop("weight_run_id", None)
        constraint = VersionConstraint.from_payload(payload)
        payload.pop("weight_version", None)
        if run_id is None:
            return None
        try:
            ref, registration_error = await _prepare_adapter(
                app, adapters, str(run_id), constraint
            )
        except (AdapterNotStaged, ValueError) as exc:
            return JSONResponse(
                {"error": f"adapter version is not ready: {exc}"},
                status_code=409,
                headers={ADAPTER_MISSING_HEADER: "1"},
            )
        if registration_error is not None:
            return Response(
                content=registration_error.content,
                status_code=registration_error.status_code,
                media_type=registration_error.headers.get("content-type"),
            )
        payload["lora_path"] = ref.identity
        return ref

    def reload_failure(
        ref: VersionRef | None, response: httpx.Response, prefix: bytes | None = None
    ) -> Response | None:
        if ref is None:
            return None
        if response.status_code == 200 and response.headers.get(
            "content-type", ""
        ).startswith("text/event-stream"):
            data = response.content if prefix is None else prefix
            end = data.find(b"\n")
            content = data[:end] if end >= 0 else data
            if not content.startswith(b"data:") or b"LoRA adapter" not in content:
                return None
            content = content.removeprefix(b"data:")
        elif response.status_code == 400:
            content = response.content
        else:
            return None
        message = _error_field(content, "message")
        registered = app.state.registered_adapters
        name = ref.identity
        current_registration = registered.get(name) is ref
        # Explicit unload also clears SGLang's path until the next load completes.
        during_unload = not current_registration and message.startswith(
            f"Got LoRA adapter that has never been loaded: {name}\n"
        )
        if not during_unload and not message.startswith(
            f"Failed to implicitly load LoRA adapter {name}:"
        ):
            return None
        if current_registration:
            registered[name] = None
        return JSONResponse({"error": {"message": message}}, status_code=503)

    async def generate_response(
        payload: dict, *, accept_version_headers: bool = False
    ) -> Response:
        ref = await resolve_adapter(payload)
        if isinstance(ref, Response):
            return ref

        remember_request(payload, payload.get("lora_path", "base"))
        response = await _post_generate(app.state.client, payload)
        failure = reload_failure(ref, response)
        if failure is not None:
            return failure
        unchanged = Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type"),
        )
        if ref is None or not response.is_success:
            return unchanged
        version_headers = {
            WEIGHT_VERSION_START_HEADER: str(ref.version),
            WEIGHT_VERSION_END_HEADER: str(ref.version),
        }
        unchanged.headers.update(version_headers)
        if accept_version_headers:
            return unchanged
        try:
            body = response.json()
        except ValueError:
            return unchanged
        if not isinstance(body, dict):
            return unchanged
        metadata = body.setdefault("meta_info", {})
        metadata["weight_version_start"] = ref.version
        metadata["weight_version_end"] = ref.version
        return JSONResponse(
            body, status_code=response.status_code, headers=version_headers
        )

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def openai(request: Request) -> Response:
        payload = await request.json()
        payload["rid"] = f"spindle-{uuid.uuid4().hex}"
        path = request.url.path
        if payload.get("stream"):
            response = await openai_response(path, payload)
        else:
            response = await app.state.request_replay.run(
                object(),
                b"",
                lambda: openai_response(path, payload),
                request.is_disconnected,
            )
            if response is None:
                response = Response(status_code=499)
        response.headers["x-spindle-replica"] = os.environ.get("MODAL_TASK_ID", "local")
        return response

    async def openai_response(path: str, payload: dict) -> Response:
        rid = payload["rid"]
        ref = await resolve_adapter(payload)
        if isinstance(ref, Response):
            return ref
        remember_request(payload, payload.get("lora_path", "base"))
        client = app.state.client
        upstream = None
        streaming = False
        try:
            upstream = await client.send(
                client.build_request("POST", path, json=payload), stream=True
            )
            media_type = upstream.headers.get("content-type")
            if upstream.status_code == 200 and (media_type or "").startswith(
                "text/event-stream"
            ):
                chunks = upstream.aiter_bytes()
                prefix = b""
                if ref is not None:
                    prefix = await _first_event(chunks)
                    failure = reload_failure(ref, upstream, prefix)
                    if failure is not None:
                        return failure
                streaming = True
                return _relay(client, upstream, rid, forget_request, prefix, chunks)
            content = await upstream.aread()
            failure = reload_failure(ref, upstream)
            if failure is not None:
                return failure
            return Response(
                content=content,
                status_code=upstream.status_code,
                media_type=media_type,
            )
        except asyncio.CancelledError:
            await _abort(client, rid)
            raise
        finally:
            if not streaming:
                if upstream is not None:
                    await upstream.aclose()
                forget_request(rid)

    return app


def _error_field(content: bytes, field: str) -> str:
    try:
        body = json.loads(content)
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    error = body.get("error", body)
    value = error.get(field) if isinstance(error, dict) else None
    return value if isinstance(value, str) else ""


async def _load_adapter(
    client: httpx.AsyncClient, name: str, path: str
) -> httpx.Response | None:
    load = {"lora_name": name, "lora_path": path, "pinned": False}
    response = await client.post("/load_lora_adapter", json=load)

    incomplete_unload = response.status_code == 400 and _error_field(
        response.content, "error_message"
    ).startswith(f"LoRA adapter '{name}' has an incomplete unload.")
    if incomplete_unload:
        try:
            unload = await client.post("/unload_lora_adapter", json={"lora_name": name})
            unload.raise_for_status()
        except httpx.HTTPError:
            return httpx.Response(503, json=response.json())
        response = await client.post("/load_lora_adapter", json=load)
    if response.is_error and not await _adapter_is_registered(client, name, path):
        return response
    return None


def _find_adapter(
    adapters: Path, run_id: str, constraint: VersionConstraint
) -> tuple[VersionRef, Path]:
    if constraint.exact_version is not None:
        ref = VersionRef(run_id, constraint.exact_version)
    else:
        staged = [
            VersionRef.parse(f"{run_id}/{path.name}")
            for path in (adapters / run_id).glob(f"{WEIGHT_PREFIX}*")
        ]
        if not staged:
            raise AdapterNotStaged(run_id)
        ref = max(staged, key=lambda item: item.version)
        if not constraint.satisfied_by(ref.version):
            raise AdapterNotStaged(
                f"{run_id} latest={ref.version} required={constraint.min_version}"
            )
    path = SnapshotBulletin(adapters).snapshot_dir(ref)
    if not _is_complete(path):
        raise AdapterNotStaged(ref.identity)
    return ref, path


def _is_complete(path: Path) -> bool:
    try:
        manifest = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return all((path / name).is_file() for name in manifest["files"])


type _AdapterLoad = asyncio.Task[tuple[VersionRef, httpx.Response | None]]


async def _prepare_adapter(
    app: FastAPI,
    adapters: Path,
    run_id: str,
    constraint: VersionConstraint,
) -> tuple[VersionRef, httpx.Response | None]:
    registered: dict[str, VersionRef | None] = app.state.registered_adapters
    if constraint.exact_version is not None:
        exact = VersionRef(run_id, constraint.exact_version)
        # A loaded adapter outlives its staged files.
        if cached := registered.get(exact.identity):
            return cached, None
    ref, path = _find_adapter(adapters, run_id, constraint)
    name = ref.identity
    if cached := registered.get(name):
        return cached, None
    pending: dict[str, _AdapterLoad] = app.state.adapter_loads
    task = pending.get(name)
    if task is None:

        async def load() -> tuple[VersionRef, httpx.Response | None]:
            error = await _load_adapter(app.state.client, name, str(path))
            if error is not None:
                if not _is_complete(path):
                    raise AdapterNotStaged(f"{name} was withdrawn while loading")
                return ref, error
            if not registered:
                timeline("sampler-lora").mark("first_adapter_loaded", adapter=name)
            registered[name] = ref
            return ref, None

        task = asyncio.create_task(load())
        pending[name] = task

        def finished(completed: _AdapterLoad) -> None:
            del pending[name]
            if not completed.cancelled():
                # A disconnected caller may leave no waiter for this failure.
                completed.exception()

        task.add_done_callback(finished)
    # One disconnected request must not cancel the load for other callers.
    return await asyncio.shield(task)


async def _first_event(chunks: AsyncIterator[bytes]) -> bytes:
    prefix = bytearray()
    async for chunk in chunks:
        prefix.extend(chunk)
        if b"\n" in chunk:
            break
    return bytes(prefix)


def _relay(
    client: httpx.AsyncClient,
    upstream: httpx.Response,
    rid: str,
    forget: Callable[[str], None],
    prefix: bytes,
    chunks: AsyncIterator[bytes],
) -> StreamingResponse:
    finished = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal finished
        if prefix:
            yield prefix
        async for chunk in chunks:
            yield chunk
        finished = True

    async def cleanup() -> None:
        try:
            await upstream.aclose()
            if not finished:
                await _abort(client, rid)
        finally:
            forget(rid)

    return ClosingStreamingResponse(
        body(),
        cleanup=cleanup,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
    )


async def _adapter_is_registered(
    client: httpx.AsyncClient, name: str, path: str
) -> bool:
    try:
        response = await client.get("/v1/models", timeout=10.0)
        response.raise_for_status()
        models = response.json().get("data", [])
        return any(
            model.get("id") == name and model.get("root") == path for model in models
        )
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return False


async def _post_generate(
    client: httpx.AsyncClient,
    payload: dict,
) -> httpx.Response:
    try:
        return await client.post("/generate", json=payload)
    except asyncio.CancelledError:
        await _abort(client, payload["rid"])
        raise


async def _abort(client: httpx.AsyncClient, rid: object) -> None:
    rids = rid if isinstance(rid, list) else [rid]
    try:
        async with asyncio.timeout(ABORT_TIMEOUT_SECONDS):
            await asyncio.gather(
                *(
                    client.post("/abort_request", json={"rid": str(item)})
                    for item in rids
                ),
                return_exceptions=True,
            )
    except TimeoutError:
        pass
