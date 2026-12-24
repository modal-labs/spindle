from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import modal
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from stitch.types import VersionConstraint, VersionRef

from spindle.stability import (
    SGLANG_CAPTURE_META_KEYS,
    CapturePlan,
    CaptureStore,
    extract_captured_sequence,
)
from spindle.startup_timing import timeline

from .bulletin import SnapshotBulletin, SnapshotNotFound
from .request_replay import RequestReplay
from .streaming import ClosingStreamingResponse


ABORT_TIMEOUT_SECONDS = 2.0
ROUTING_CATALOG_PATH = Path("/tmp/spindle-routing-work.json")
ROUTING_CATALOG_REFRESH_SECONDS = 0.5
WEIGHT_VERSION_START_HEADER = "x-spindle-weight-version-start"
WEIGHT_VERSION_END_HEADER = "x-spindle-weight-version-end"
ACCEPT_VERSION_HEADERS_HEADER = "x-spindle-accept-version-headers"
MAX_INLINE_STAMP_BYTES = 1 << 20


def _routing_adapter(payload: dict) -> str:
    """Exact pins are known before load; other requests use the resolved path."""
    constraint = VersionConstraint.from_payload(payload)
    run_id = payload.get("weight_run_id")
    if run_id is not None and constraint.exact_version is not None:
        return VersionRef(str(run_id), constraint.exact_version).identity
    return payload.get("lora_path", "base")


FETCH_METRICS_TIMEOUT_SECONDS = 2.0


def create_app(
    bulletin: SnapshotBulletin,
    upstream_url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    upstream_admin_key: str | None = None,
    capture_store: CaptureStore | None = None,
    capture_num_layers: int | None = None,
    capture_experts_per_token: int | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = httpx.AsyncClient(
            base_url=upstream_url.rstrip("/"),
            timeout=3000,
            trust_env=False,
            transport=transport,
            headers=(
                {"Authorization": f"Bearer {upstream_admin_key}"}
                if upstream_admin_key
                else None
            ),
            # SGLang owns admission. Long generations must not exhaust the
            # HTTP pool before its configured concurrency or block control calls.
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
        )
        app.state.adapter_lock = asyncio.Lock()
        app.state.registered_adapters = {}
        app.state.adapter_resolutions = {}
        app.state.routing_requests = {}
        app.state.request_work = {}
        app.state.routing_catalog = {}
        app.state.routing_read_at = 0.0
        app.state.request_replay = RequestReplay()
        try:
            yield
        finally:
            await app.state.request_replay.aclose()
            pending = list(app.state.adapter_resolutions.values())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await app.state.client.aclose()

    app = FastAPI(lifespan=lifespan)

    @app.get("/metrics")
    async def metrics() -> Response:
        try:
            response = await app.state.client.get(
                "/metrics", timeout=FETCH_METRICS_TIMEOUT_SECONDS
            )
        except httpx.RequestError:
            return Response(status_code=503)
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type"),
        )

    @app.get("/routing-state")
    async def routing_state():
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

    @app.get("/health")
    async def health() -> Response:
        response = await app.state.client.get("/health")
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type"),
        )

    @app.post("/generate")
    async def generate(request: Request) -> Response:
        payload = await request.json()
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

    def forget_request(rid) -> None:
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
                app, bulletin, str(run_id), constraint
            )
        except (SnapshotNotFound, ValueError) as exc:
            return JSONResponse(
                {"error": f"adapter version is not ready: {exc}"},
                status_code=409,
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
        # Explicit unload also clears SGLang's path until the locked load completes.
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
        capture_spec = payload.pop("_spindle_capture", None)
        output_top = capture_spec and capture_spec.get("plan", {}).get(
            "use_output_top_logprobs"
        )
        if output_top:
            # SGLang can return the top 32 without filtering the sampling distribution.
            payload.pop("sampling_logprobs_mode", None)
            payload.pop("return_sampling_mask", None)
            prompt_top = payload.get("top_logprobs_num", 0)
            payload["top_logprobs_num"] = max(32, prompt_top)
        ref = await resolve_adapter(payload)
        if isinstance(ref, Response):
            return ref

        remember_request(payload, payload.get("lora_path", "base"))
        response = await _post_generate(app.state.client, payload)
        failure = reload_failure(ref, response)
        if failure is not None:
            return failure
        served_version = ref.version if ref is not None else None
        version_headers = (
            {
                WEIGHT_VERSION_START_HEADER: str(served_version),
                WEIGHT_VERSION_END_HEADER: str(served_version),
            }
            if served_version is not None and response.is_success
            else None
        )
        needs_capture = capture_spec is not None and response.is_success
        needs_inline_stamp = version_headers is not None and (
            not accept_version_headers
            or len(response.content) <= MAX_INLINE_STAMP_BYTES
        )
        if not needs_capture and not needs_inline_stamp:
            return Response(
                content=response.content,
                status_code=response.status_code,
                media_type=response.headers.get("content-type"),
                headers=version_headers,
            )
        try:
            body = response.json()
        except ValueError:
            return Response(
                content=response.content,
                status_code=response.status_code,
                media_type=response.headers.get("content-type"),
                headers=version_headers,
            )
        if version_headers is not None and isinstance(body, dict):
            metadata = body.setdefault("meta_info", {})
            metadata["weight_version_start"] = served_version
            metadata["weight_version_end"] = served_version
        if needs_capture and isinstance(body, dict):
            if output_top and 0 < prompt_top < 32:
                for row in body.get("meta_info", {}).get("input_top_logprobs") or ():
                    if row:
                        del row[prompt_top:]
            if _is_aborted_generation(body):
                meta = body.get("meta_info")
                if isinstance(meta, dict):
                    for key in SGLANG_CAPTURE_META_KEYS:
                        meta.pop(key, None)
            else:
                if capture_store is None:
                    return JSONResponse(
                        {
                            "error": "stability capture store is not configured on this replica"
                        },
                        status_code=500,
                    )
                try:
                    await _persist_capture(
                        capture_store,
                        body,
                        payload.get("input_ids") or (),
                        capture_spec,
                        num_layers=capture_num_layers,
                        experts_per_token=capture_experts_per_token,
                    )
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(
            body, status_code=response.status_code, headers=version_headers
        )

    @app.post("/tokenize")
    async def tokenize(request: Request) -> Response:
        response = await app.state.client.post(
            "/tokenize",
            content=await request.body(),
            headers={"content-type": "application/json"},
        )
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type"),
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


async def _prepare_adapter(
    app: FastAPI,
    bulletin: SnapshotBulletin,
    run_id: str,
    constraint: VersionConstraint,
) -> tuple[VersionRef, httpx.Response | None]:
    ref = (
        VersionRef(run_id, constraint.exact_version)
        if constraint.exact_version is not None
        else None
    )
    registered: dict[str, VersionRef | None] = app.state.registered_adapters
    if ref is not None and (cached := registered.get(ref.identity)):
        return cached, None
    key = (run_id, constraint.exact_version, constraint.min_version)
    pending = app.state.adapter_resolutions
    task = pending.get(key)
    if task is None:

        async def prepare() -> tuple[VersionRef, httpx.Response | None]:
            # Reload must not hide paths while SGLang reads a new adapter.
            async with app.state.adapter_lock:
                if ref is not None:
                    if cached := registered.get(ref.identity):
                        return cached, None
                    resolved = ref
                    try:
                        path = await asyncio.to_thread(bulletin.resolve, resolved)
                    except SnapshotNotFound:
                        # Exact versions are immutable: reload only if this mount
                        # does not yet contain the complete requested snapshot.
                        await bulletin.refresh()
                        path = await asyncio.to_thread(bulletin.resolve, resolved)
                else:
                    # Latest/minimum requests must see newly published policies.
                    await bulletin.refresh()
                    resolved = bulletin.read_latest(run_id)
                    if resolved is None:
                        raise SnapshotNotFound(run_id)
                    if (
                        constraint.min_version is not None
                        and resolved.version < constraint.min_version
                    ):
                        raise SnapshotNotFound(
                            f"{run_id} latest={resolved.version} required={constraint.min_version}"
                        )
                    if cached := registered.get(resolved.identity):
                        return cached, None
                    path = await asyncio.to_thread(bulletin.resolve, resolved)
                error = await _load_adapter(
                    app.state.client, resolved.identity, str(path)
                )
                if error is not None:
                    return resolved, error
                if not registered:
                    timeline("sampler-sidecar").mark(
                        "first_adapter_loaded", adapter=resolved.identity
                    )
                registered[resolved.identity] = resolved
                return resolved, None

        task = asyncio.create_task(prepare())
        pending[key] = task

        def finished(completed):
            if pending.get(key) is completed:
                del pending[key]
            if not completed.cancelled():
                # A disconnected caller may leave no waiter for this failure.
                completed.exception()

        task.add_done_callback(finished)
    # Share only in-flight work. Later requests still resolve the latest version.
    # One disconnected request must not cancel registration for other callers.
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


async def _abort(client: httpx.AsyncClient, rid) -> None:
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


def _is_aborted_generation(body: dict) -> bool:
    meta = body.get("meta_info")
    if not isinstance(meta, dict):
        return False
    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        finish = finish.get("type")
    return finish == "abort"


def _response_tokens(body: dict) -> list[int]:
    meta = body.get("meta_info") or {}
    token_logprobs = meta.get("output_token_logprobs")
    if token_logprobs:
        return [
            int(item["token_id"]) if isinstance(item, dict) else int(item[1])
            for item in token_logprobs
        ]
    return [int(token) for token in (body.get("output_ids") or ())]


async def _persist_capture(
    store: CaptureStore,
    body: dict,
    input_ids: list[int] | tuple[int, ...],
    spec: dict,
    *,
    num_layers: int | None = None,
    experts_per_token: int | None = None,
) -> None:
    meta = body.setdefault("meta_info", {})
    plan = CapturePlan.model_validate(spec["plan"])
    if plan.use_output_top_logprobs:
        top = meta.pop("output_top_logprobs", None)
        selected = meta.get("output_token_logprobs")
        if top is None or selected is None or any(not row for row in top):
            raise ValueError("sampler did not return output top logprobs")
        meta["output_token_sampling_mask"] = [
            [item[1] for item in row[:32]] for row in top
        ]
        meta["output_token_sampling_logprobs"] = [
            [item[0] for item in row[:32]] for row in top
        ]
        meta["output_token_sampling_selected_logprobs"] = [item[0] for item in selected]
    captured = await asyncio.to_thread(
        extract_captured_sequence,
        meta,
        [int(t) for t in input_ids],
        _response_tokens(body),
        session_id=str(spec["session_id"]),
        sequence_id=str(spec["sequence_id"]),
        temperature=float(spec.get("temperature", 1.0)),
        plan=plan,
        num_layers=num_layers,
        experts_per_token=experts_per_token,
        strip_meta=True,
    )
    await store.write_sequence(captured)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--upstream-url", required=True)
    parser.add_argument("--bulletin-root", required=True)
    parser.add_argument("--bulletin-volume", default="")
    parser.add_argument("--capture-store", choices=("none", "dict"), default="none")
    parser.add_argument("--capture-app-id", default="")
    parser.add_argument("--capture-num-layers", type=int, default=None)
    parser.add_argument("--capture-experts-per-token", type=int, default=None)
    args = parser.parse_args()

    refresh = None
    if args.bulletin_volume:
        refresh = modal.Volume.from_name(args.bulletin_volume, version=2).reload
    bulletin = SnapshotBulletin(Path(args.bulletin_root), refresh=refresh)
    capture_store: CaptureStore | None = None
    if args.capture_store == "dict":
        # Avoid importing provider-specific Modal store when capture is disabled.
        from spindle.providers.modal.capture_store import ModalDictCaptureStore

        capture_store = ModalDictCaptureStore(app_id=args.capture_app_id or None)
    uvicorn.run(
        create_app(
            bulletin,
            args.upstream_url,
            upstream_admin_key=os.environ.get("SPINDLE_SGLANG_ADMIN_KEY"),
            capture_store=capture_store,
            capture_num_layers=args.capture_num_layers,
            capture_experts_per_token=args.capture_experts_per_token,
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
