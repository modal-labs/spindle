from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any, Protocol

import httpx
import zstandard
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spindle.backends.miles_config import check_lora_request
from spindle.engine.api import JSON_OPERATIONS, OperationKind, submit_json_operation
from spindle.engine.operations import parse_model_spec
from spindle.errors import (
    EngineSaturated,
    ModelLost,
    RecordNotFound,
    RecordUnavailable,
    SequenceConflict,
)
from spindle.inference.sampling import validate_sample_request
from spindle.inference.streaming import ClosingStreamingResponse
from spindle.proto import tinker_public_pb2
from spindle.proto.responses import PROTOBUF_MEDIA_TYPE, EncodedResult, encode_result
from spindle.providers.contracts import Parameterization
from spindle.request_timing import enabled as request_timing_enabled
from spindle.request_timing import mark
from spindle.stability import resolve_capture_plan, stability_request_is_active
from spindle.telemetry.trainer import CommandMiddleware
from spindle.usage import DirectorySink, TooMuchUsage, billing_usage, usage_window
from spindle.version import __version__, source_commit

from .deployments import (
    DeploymentConflict,
    DeploymentNotFound,
    DeploymentRequest,
    DeploymentRoutes,
    RegistryUnavailable,
    Routable,
)
from .keys import placement_key
from .openai_compat import (
    CAPTURE_HEADER,
    OPENAI_PREFIX,
    OpenAICaptures,
    capture_id,
    capture_request,
    captured_turn,
    openai_error_body,
    openai_request,
    parse_model,
)
from .queues import QueueLimits, SharedSnapshot, describe_queues
from .records import ModelRecord, SamplerArtifactRecord
from .service import ControlPlane, FutureResolutionStatus, SamplerTarget

ERROR_STATUSES: tuple[tuple[type[Exception], int, str], ...] = (
    (ModelLost, 410, "model_lost"),
    (EngineSaturated, 429, "saturated"),
    (SequenceConflict, 409, "conflict"),
    (RecordUnavailable, 409, "conflict"),
    (RecordNotFound, 404, "not_found"),
    (DeploymentConflict, 409, "conflict"),
    (DeploymentNotFound, 404, "not_found"),
    (RegistryUnavailable, 503, "registry_unavailable"),
    (RequestValidationError, 400, "invalid_request"),
    (ValueError, 400, "invalid_request"),
    (httpx.TransportError, 503, "engine_unreachable"),
)

OPENAI_MODEL_CACHE_S = 10.0

EXTERNAL_WEIGHTS_FILES_PREFIX = "/api/v1/external_weights_files/"
EXTERNAL_WEIGHTS_URL_TTL_S = 3600.0

# How long a finished billing read answers requests for the same window.
BILLING_READ_KEPT_S = 600


def error_response(status_code: int, content: dict[str, object]) -> JSONResponse:
    # Modal's proxy compresses responses unless they set an encoding, dropping
    # Content-Length, and the Tinker SDK retries a 400 without one for minutes.
    return JSONResponse(
        status_code=status_code,
        content=content,
        headers={"Content-Encoding": "identity"},
    )


def openai_error(status_code: int, message: str, kind: str) -> JSONResponse:
    return error_response(
        status_code,
        {"error": {"message": message, "type": kind, "code": status_code}},
    )


def openai_exception(exc: Exception) -> JSONResponse:
    if isinstance(exc, HTTPException):
        return openai_error(exc.status_code, str(exc.detail), "invalid_request")
    for kind, status_code, error in ERROR_STATUSES:
        if isinstance(exc, kind):
            return openai_error(status_code, str(exc), error)
    logging.getLogger(__name__).error("OpenAI request failed", exc_info=exc)
    return openai_error(500, str(exc), "internal")


class BillingReadFailed(Exception):
    pass


class CreateSessionBody(BaseModel):
    tags: tuple[str, ...] = ()
    user_metadata: dict[str, str] | None = None
    sdk_version: str | None = None


class SessionHeartbeatBody(BaseModel):
    session_id: str


class FinishReason(BaseModel):
    type: str


class FinishSessionBody(BaseModel):
    reason: FinishReason
    detail: str | None = None


class RolloutPoolBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_containers: int | None = Field(default=None, ge=0)
    max_containers: int | None = Field(default=None, ge=1)
    scaledown_window: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> RolloutPoolBody:
        if None not in (self.min_containers, self.max_containers) and (
            self.min_containers > self.max_containers
        ):
            raise ValueError("min_containers cannot exceed max_containers")
        return self


class CreateModelBody(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    session_id: str
    model_seq_id: int
    base_model: str
    lora_config: dict[str, Any] | None = None
    parameterization: dict[str, str] | None = None
    optimizer_config: dict[str, Any] | None = None
    rollout: RolloutPoolBody | None = None
    user_metadata: dict[str, str] | None = None


class ModelIdBody(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str


class OperationEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())

    model_id: str
    seq_id: int


class LoadWeightsBody(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())

    model_id: str | None = None
    seq_id: int | None = None
    session_id: str | None = None
    model_seq_id: int | None = None
    base_model: str | None = None
    user_metadata: dict[str, Any] | None = None
    path: str
    optimizer: bool = False
    weights_access_token: str | None = None


class WeightsInfoBody(BaseModel):
    tinker_path: str


class RetrieveFutureBody(BaseModel):
    request_id: str
    allow_metadata_only: bool = False


class CreateSamplingSessionBody(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    session_id: str
    sampling_session_seq_id: int
    base_model: str | None = None
    model_path: str | None = None


class SampleEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")

    sampling_session_id: str
    seq_id: int
    cache_affinity_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
    )

    @model_validator(mode="after")
    def _nonblank_cache_affinity_key(self) -> SampleEnvelope:
        if self.cache_affinity_key is not None and not self.cache_affinity_key.strip():
            raise ValueError("cache_affinity_key must not be blank")
        return self


class ExternalWeightsStore(Protocol):
    async def external_weights_files(
        self, artifact: SamplerArtifactRecord
    ) -> dict[str, int]: ...

    def read_external_weights(
        self, artifact: SamplerArtifactRecord, name: str
    ) -> AsyncIterator[bytes]: ...


class SaveWeightsExternalBody(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())

    model_id: str
    seq_id: int
    path: str
    ttl_seconds: int | None = None
    age_encryption_recipients: list[str] | None = None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def sign_download(key: bytes, claims: dict[str, object]) -> str:
    payload = _b64(json.dumps(claims, sort_keys=True).encode())
    return f"{payload}.{_b64(hmac.digest(key, payload.encode(), hashlib.sha256))}"


def verify_download(key: bytes, token: str, now: float) -> dict[str, Any]:
    payload, _, mac = token.partition(".")
    expected = _b64(hmac.digest(key, payload.encode(), hashlib.sha256))
    if not hmac.compare_digest(mac.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="invalid download URL")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    if claims["expires"] <= now:
        raise HTTPException(status_code=403, detail="download URL expired")
    return claims


class SaveWeightsForSamplerBody(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())

    model_id: str
    seq_id: int
    path: str | None = None
    sampling_session_seq_id: int | None = None
    ttl_seconds: int | None = None


def _training_envelope(
    body: bytes, content_type: str, encoding: str
) -> tuple[int, dict]:
    if encoding == "zstd":
        body = zstandard.ZstdDecompressor().decompress(body)
    if content_type.startswith("application/x-protobuf"):
        message = tinker_public_pb2.ForwardBackwardRequest()
        message.ParseFromString(body)
        identity = {"model_id": message.model_id, "seq_id": message.seq_id}
    else:
        parsed = json.loads(body)
        identity = {"model_id": parsed.get("model_id"), "seq_id": parsed.get("seq_id")}
    return len(body), identity


def _deployment_summary(definition: Routable) -> dict[str, object]:
    return {
        "name": definition.name,
        "definition_id": definition.definition_id,
        "base_model": definition.model,
        "weights_repo": definition.weights_repo,
        "parameterization": definition.parameterization,
        "max_context_length": definition.max_context_length,
    }


async def _relay_events(chunks: AsyncGenerator[bytes]) -> AsyncIterator[bytes]:
    try:
        async for chunk in chunks:
            yield chunk
    except Exception as exc:
        error = {"message": str(exc), "type": type(exc).__name__}
        yield f"data: {json.dumps({'error': error})}\n\n".encode()


def create_control_plane_app(
    control_plane: ControlPlane,
    definitions: DeploymentRoutes | Iterable[Any],
    *,
    api_key: str | None = None,
    retrieve_window: float = 30.0,
    checkpoint_volume: str = "spindle-checkpoints",
    apps_status: Callable[[Routable], Awaitable[dict[str, str]]] | None = None,
    deploy_apps: Callable[[Routable], Awaitable[None]] | None = None,
    stop_apps: Callable[[Routable], Awaitable[None]] | None = None,
    usage_sink: DirectorySink | None = None,
    openai_sample: Callable[[dict], AsyncGenerator[Any]] | None = None,
    openai_captures: OpenAICaptures | None = None,
    external_weights: ExternalWeightsStore | None = None,
) -> FastAPI:
    routes = (
        definitions
        if isinstance(definitions, DeploymentRoutes)
        else DeploymentRoutes.from_definitions(definitions)
    )

    async def supports_model(model_name: str) -> bool:
        return await routes.select(model_name) is not None

    signing_key = hmac.digest(
        (api_key or "").encode(), b"external weights download", hashlib.sha256
    )

    async def authorize(request: Request) -> None:
        if api_key is None:
            return
        if request.url.path.startswith(EXTERNAL_WEIGHTS_FILES_PREFIX):
            return  # The signed URL is the credential.
        key = request.headers.get("x-api-key")
        if key is None and request.url.path.startswith(OPENAI_PREFIX):
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            key = token if scheme.lower() == "bearer" else None
        if key != api_key:
            raise HTTPException(status_code=401, detail="unauthorized")

    app = FastAPI(dependencies=[Depends(authorize)])

    app.add_middleware(CommandMiddleware)

    async def skip_rejected_operation(request: Request, exc: Exception) -> None:
        path = request.url.path
        if api_key is not None and request.headers.get("x-api-key") != api_key:
            return
        if path == "/api/v1/forward_backward":
            _, body = await asyncio.to_thread(
                _training_envelope,
                await request.body(),
                request.headers.get("content-type", "application/json"),
                request.headers.get("content-encoding", "identity"),
            )
        elif path in {
            "/api/v1/save_weights_external",
            *(f"/api/v1/{kind.value}" for kind in JSON_OPERATIONS),
        }:
            body = (
                exc.body
                if isinstance(exc, RequestValidationError)
                else await request.json()
            )
        else:
            return
        if not isinstance(body, Mapping):
            return
        model_id = body.get("model_id")
        seq_id = body.get("seq_id")
        if (
            not isinstance(model_id, str)
            or isinstance(seq_id, bool)
            or not isinstance(seq_id, int)
            or seq_id <= 0
        ):
            return
        engine = await control_plane.engine_for(model_id)
        await engine.skip_sequence(model_id, seq_id, str(exc))

    async def handle_error(request: Request, exc: Exception) -> JSONResponse:
        for kind, status_code, error in ERROR_STATUSES:
            if isinstance(exc, kind):
                if isinstance(exc, RequestValidationError | ValueError):
                    try:
                        await skip_rejected_operation(request, exc)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "skip rejected operation on %s", request.url.path
                        )
                return error_response(
                    status_code, {"error": error, "message": str(exc)}
                )
        error_id = uuid.uuid4().hex
        logging.getLogger(__name__).error(
            "unhandled error %s on %s", error_id, request.url.path, exc_info=exc
        )
        return error_response(
            500, {"error": "internal", "message": str(exc), "error_id": error_id}
        )

    for kind in (*(entry[0] for entry in ERROR_STATUSES), Exception):
        app.add_exception_handler(kind, handle_error)

    @app.exception_handler(HTTPException)
    async def handle_http_exception(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        error = {401: "unauthorized", 405: "unsupported"}.get(
            exc.status_code, "invalid_request"
        )
        if request.url.path.startswith(OPENAI_PREFIX):
            return openai_error(exc.status_code, str(exc.detail), error)
        return error_response(
            exc.status_code, {"error": error, "message": str(exc.detail)}
        )

    @app.get("/api/v1/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/get_server_capabilities")
    async def get_server_capabilities() -> dict[str, object]:
        return {
            "supported_models": [
                model.model_dump(exclude_none=True)
                for model in await routes.capabilities()
            ],
            "spindle_version": __version__,
            "spindle_commit": source_commit(),
        }

    @app.get("/api/v1/spindle/deployments")
    async def list_deployments():
        definitions = await routes.definitions()
        rows = [_deployment_summary(d) for d in definitions]
        if apps_status is not None:
            statuses = await asyncio.gather(*(apps_status(d) for d in definitions))
            for row, status in zip(rows, statuses):
                row.update(status)
        return {"deployments": rows}

    @app.post("/api/v1/spindle/deployments", status_code=202)
    async def add_deployment(body: DeploymentRequest):
        deployment = await routes.build(body)
        config = await routes.add(deployment)
        summary = _deployment_summary(deployment)  # ty: ignore[invalid-argument-type]
        if deploy_apps is not None:
            await deploy_apps(deployment)  # ty: ignore[invalid-argument-type]
        if apps_status is not None:
            summary.update(await apps_status(deployment))  # ty: ignore[invalid-argument-type]
        return {"deployment": summary, "config": config}

    async def placed_models(name: str) -> list[dict[str, object]]:
        placed = []
        for _, value in await control_plane.kv.list_items("model:"):
            model = ModelRecord.model_validate(value)
            if model.engine_definition_id == name and await control_plane.kv.get(
                placement_key(model.model_id)
            ):
                placed.append(
                    {
                        "model_id": model.model_id,
                        "session_id": model.session_id,
                        "created_at": model.created_at,
                    }
                )
        return placed

    @app.delete("/api/v1/spindle/deployments/{name}")
    async def remove_deployment(name: str, force: bool = False):
        current = await routes.get(name)
        if current is None:
            raise DeploymentNotFound(f"no deployment named {name!r}")
        placed = await placed_models(name)
        if placed and not force:
            return JSONResponse(
                status_code=409,
                content={
                    "error": "conflict",
                    "message": f"{len(placed)} model(s) still train on {name!r}; "
                    "retry with force=true to remove it anyway",
                    "models": placed,
                },
            )
        # Stop the apps first, so a failed stop leaves the config for a retry.
        if stop_apps is not None:
            await stop_apps(current)
        removed = await routes.remove(name)
        if stop_apps is not None:
            # Again, for an app the deploy worker finished between the stop and the removal.
            await stop_apps(current)
        if placed:
            logging.getLogger(__name__).warning(
                "Removed %s; orphaned models %s",
                name,
                [model["model_id"] for model in placed],
            )
        return {"deployment": _deployment_summary(removed)}  # ty: ignore[invalid-argument-type]

    async def trained_recipes():
        definitions = await routes.definitions()
        return [d for d in definitions if getattr(d, "recipe", None) is not None]

    async def read_queues(now):
        limits = [
            QueueLimits(
                d.definition_id,
                slots_per_trainer=d.recipe.trainer_max_clients_per_instance,
                max_trainers=d.recipe.trainer_max_instances,
            )
            for d in await trained_recipes()
        ]
        return await describe_queues(
            control_plane.kv, control_plane.engines, limits, now
        )

    queue_snapshot = SharedSnapshot(read_queues, lambda: control_plane.clock())

    @app.get("/api/v1/spindle/queues")
    async def queues():
        observed_at, snapshot = await queue_snapshot.get()
        return {
            "observed_at": observed_at,
            "queues": [
                {
                    "name": d.name,
                    "base_model": d.model,
                    "parameterization": d.parameterization,
                    **asdict(snapshot[d.definition_id]),
                }
                for d in await trained_recipes()
                if d.definition_id in snapshot
            ],
        }

    @app.post("/api/v1/client/config")
    async def client_config() -> dict[str, object]:
        return {
            "pjwt_auth_enabled": False,
            "credential_default_source": "api_key",
            "parallel_fwdbwd_chunks": True,
            "proto_write_fwdbwd": True,
            "proto_compress_fwdbwd": True,
            "use_pyqwest_transport": True,
            "create_model_via_load_weights": True,
        }

    @app.post("/api/v1/client/dynamic_config")
    async def client_dynamic_config() -> dict[str, int]:
        return {"refresh_interval_sec": 300}

    @app.post("/api/v1/telemetry")
    async def telemetry() -> dict[str, str]:
        return {"status": "accepted"}

    @app.post("/api/v1/create_session")
    async def create_session(body: CreateSessionBody) -> dict[str, object]:
        session = await control_plane.create_session(
            tags=body.tags,
            user_metadata=body.user_metadata,
            sdk_version=body.sdk_version,
        )
        return {"type": "create_session", "session_id": session.session_id}

    # Reads hold the sink's lock and can take minutes, so they run one at a time. A
    # request for a window already being read, or read in the last few minutes, gets
    # that read's answer, so a client that timed out can ask again.
    billing_reads = ThreadPoolExecutor(1, thread_name_prefix="billing-reads")
    reads: dict[tuple[datetime, datetime], asyncio.Future] = {}

    def read_billing_usage(
        sink: DirectorySink, window: tuple[datetime, datetime]
    ) -> dict[str, object]:
        try:
            return billing_usage(sink, *window)
        except TooMuchUsage:
            raise
        except Exception as exc:
            raise BillingReadFailed from exc

    @app.get("/api/v1/billing/usage/events")
    async def billing_usage_events(
        starting_on: str, ending_before: str
    ) -> dict[str, object]:
        # Errors here are 4xx: the Tinker SDK retries any 5xx for minutes.
        if usage_sink is None:
            raise HTTPException(status_code=404, detail="usage is not recorded here")
        window = usage_window(starting_on, ending_before)
        read = reads.get(window)
        if read is None:
            loop = asyncio.get_running_loop()
            read = loop.run_in_executor(
                billing_reads, read_billing_usage, usage_sink, window
            )
            reads[window] = read

            def forget(done: asyncio.Future) -> None:
                failed = done.cancelled() or done.exception() is not None
                loop.call_later(
                    0 if failed else BILLING_READ_KEPT_S, reads.pop, window, None
                )

            read.add_done_callback(forget)
        try:
            return await asyncio.shield(read)
        except BillingReadFailed as exc:
            raise HTTPException(
                status_code=424, detail="reading usage from the Volume failed"
            ) from exc

    @app.post("/api/v1/session_heartbeat")
    async def session_heartbeat(body: SessionHeartbeatBody) -> dict[str, str]:
        await control_plane.heartbeat(body.session_id)
        return {"type": "session_heartbeat"}

    @app.post("/api/v1/sessions/{session_id}/finish")
    async def finish_session(session_id: str, body: FinishSessionBody) -> None:
        await control_plane.close_session(session_id, body.reason.type)

    @app.post("/api/v1/create_model")
    async def create_model(body: CreateModelBody) -> dict[str, object]:
        if not await supports_model(body.base_model):
            raise HTTPException(
                status_code=400,
                detail=f"unsupported base_model: {body.base_model}",
            )
        if body.optimizer_config is not None:
            family = body.optimizer_config.get("type")
            if family != "adamw":
                logging.getLogger(__name__).warning(
                    "rejected unsupported optimizer: %s", family
                )
                raise ValueError(f"optimizer family {family} is not supported")
        if body.parameterization is None:
            parameterization: Parameterization | None = (
                "lora" if body.lora_config is not None else None
            )
        else:
            if body.lora_config is not None:
                raise ValueError(
                    "parameterization and lora_config cannot both be provided"
                )
            if set(body.parameterization) != {"type"}:
                raise ValueError("parameterization must contain only type")
            value = body.parameterization["type"]
            if value not in ("lora", "full"):
                raise ValueError(f"unsupported parameterization type: {value}")
            parameterization = value
        if parameterization is None:
            raise ValueError("parameterization is required when lora_config is absent")
        if parameterization == "lora" and body.lora_config is None:
            raise ValueError("lora parameterization is configured through lora_config")
        if body.rollout is not None and parameterization != "full":
            raise ValueError("rollout is only configurable for full parameterization")
        selected = await routes.select(body.base_model, parameterization)
        if selected is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{parameterization} parameterization is not available for "
                    f"{body.base_model}"
                ),
            )
        spec = {
            "base_model": selected.model,
            "lora_config": body.lora_config,
            "parameterization": {"type": parameterization},
            "rollout": body.rollout and body.rollout.model_dump(exclude_none=True),
            "user_metadata": body.user_metadata,
        }
        # Reject before a trainer starts for a LoRA it would refuse.
        miles = getattr(selected, "trainer_settings", {}).get("miles")
        lora = parse_model_spec(spec).lora_config
        if miles is not None and lora is not None:
            check_lora_request(
                tuple(miles["target_modules"]),
                miles["max_lora_rank"],
                rank=lora.rank,
                train_attn=lora.train_attn,
                train_mlp=lora.train_mlp,
                train_unembed=lora.train_unembed,
            )
        creation = await control_plane.create_model(
            session_id=body.session_id,
            model_seq_id=body.model_seq_id,
            definition_id=selected.definition_id,
            spec=spec,
        )
        return {
            "request_id": creation.request_id,
            "model_id": creation.model.model_id,
        }

    async def select_sampler(
        base_model: str | None, model_path: str | None, mode: str | None = None
    ) -> Routable | None:
        selected = await routes.select(base_model, mode) if base_model else None
        if model_path and selected and selected.model == base_model:
            selected = None
        if model_path is None and selected is None:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported base_model: {base_model}",
            )
        return selected

    @app.post("/api/v1/create_sampling_session")
    async def create_sampling_session(
        body: CreateSamplingSessionBody,
    ) -> dict[str, str]:
        if body.base_model is None and body.model_path is None:
            raise HTTPException(
                status_code=400,
                detail="base_model or model_path is required",
            )
        selected = await select_sampler(body.base_model, body.model_path)
        session = await control_plane.create_sampling_session(
            session_id=body.session_id,
            sampling_session_seq_id=body.sampling_session_seq_id,
            base_model=selected.model if selected else body.base_model,
            model_path=body.model_path,
            engine_definition_id=selected.definition_id if selected else None,
            definition_ids={d.definition_id for d in await routes.definitions()},
        )
        if not await supports_model(session.base_model):
            raise HTTPException(
                status_code=400,
                detail=f"unsupported base_model: {session.base_model}",
            )
        return {
            "type": "create_sampling_session",
            "sampling_session_id": session.sampling_session_id,
        }

    @app.post("/api/v1/asample")
    async def asample(body: SampleEnvelope) -> dict[str, object]:
        request = body.model_dump(mode="json")
        if body.cache_affinity_key is None:
            request.pop("cache_affinity_key")
        # Never trust client-supplied internal fields.
        request.pop("_stability_capture_plan", None)
        validate_sample_request(request)
        capture_plan: dict[str, object] | None = None
        record_stability = request.get("record_stability_info")
        if stability_request_is_active(record_stability):
            sampling_session = await control_plane.get_sampling_session(
                body.sampling_session_id
            )
            definition = (
                await routes.get(sampling_session.engine_definition_id)
                if sampling_session.engine_definition_id
                else await routes.select(sampling_session.base_model)
            )
            if getattr(definition, "parameterization", None) == "full":
                raise ValueError(
                    "record_stability_info is not supported for full-parameter rollout pools"
                )
            recipe = getattr(definition, "recipe", None)
            recipe_stability = (
                getattr(recipe, "stability_info", None)
                if recipe is not None
                else getattr(definition, "stability_info", None)
            )
            backend_name = (
                getattr(recipe, "backend", None)
                if recipe is not None
                else getattr(definition, "backend", None)
            )
            plan = resolve_capture_plan(
                record_stability,
                recipe_stability,
                sampling_params=request.get("sampling_params") or {},
                supports_head_tail=backend_name != "megatron",
            )
            if plan is not None:
                capture_plan = plan.to_wire_dict()
        request_id = (
            await control_plane.submit_sample(request, capture_plan=capture_plan)
            if capture_plan is not None
            else await control_plane.submit_sample(request)
        )
        # Return one sequence id per sample, derived from the idempotent request
        # id so a resubmitted sample gets the same ids. Tinker SDK 0.26 and
        # later require them.
        num_samples = request.get("num_samples", 1)
        if isinstance(num_samples, bool) or not isinstance(num_samples, int):
            num_samples = 1
        return {
            "request_id": request_id,
            "sample_sequence_ids": [
                f"{request_id}:{index}" for index in range(max(num_samples, 0))
            ],
        }

    @app.get("/api/v1/samplers/{sampling_session_id}")
    async def get_sampler(sampling_session_id: str) -> dict[str, object]:
        session = await control_plane.get_sampling_session(sampling_session_id)
        return {
            "sampler_id": session.sampling_session_id,
            "base_model": session.base_model,
            "model_path": session.model_path,
        }

    async def resolve_openai_model(model: object) -> SamplerTarget:
        base_model, model_path = parse_model(model)
        selected = await select_sampler(base_model, model_path, "lora")
        definitions = {d.definition_id: d for d in await routes.definitions()}
        target = await control_plane.resolve_sampler(
            base_model=selected.model if selected else base_model,
            model_path=model_path,
            engine_definition_id=selected.definition_id if selected else None,
            definition_ids=definitions.keys(),
        )
        if not await supports_model(target.base_model):
            raise ValueError(f"unsupported base_model: {target.base_model}")
        definition = definitions.get(target.engine_definition_id)
        if definition is None or definition.parameterization != "lora":
            raise ValueError("the OpenAI API serves LoRA configs only")
        return target

    openai_models: dict[object, tuple[float, asyncio.Future[SamplerTarget]]] = {}

    async def openai_target(model: object) -> SamplerTarget:
        now = time.monotonic()
        entry = openai_models.get(model) if isinstance(model, str) else None
        if (
            entry is None
            or now - entry[0] > OPENAI_MODEL_CACHE_S
            or (entry[1].done() and entry[1].exception() is not None)
        ):
            if len(openai_models) >= 1024:
                openai_models.clear()
            entry = (now, asyncio.ensure_future(resolve_openai_model(model)))
            if isinstance(model, str):
                openai_models[model] = entry
        return await asyncio.shield(entry[1])

    async def openai_route(route: str, request: Request) -> Response:
        if openai_sample is None:
            return openai_error(
                404, "this deployment does not serve the OpenAI API", "not_found"
            )
        try:
            body = await request.json()
            shaped = openai_request(route, body)
            capture = request.headers.get(CAPTURE_HEADER)
            omitted: tuple[str, ...] = ()
            if capture is not None:
                if openai_captures is None:
                    return openai_error(
                        404, "this deployment does not capture requests", "not_found"
                    )
                capture = capture_id(capture)
                omitted = capture_request(route, shaped)
            target = await openai_target(shaped.get("model"))
            chunks = openai_sample(
                {
                    "request_id": f"oai-{uuid.uuid4().hex}",
                    "session_id": None,
                    "sampling_session_id": None,
                    "base_model": target.base_model,
                    "engine_definition_id": target.engine_definition_id,
                    "model_path": target.model_path,
                    "model_id": target.model_id,
                    "publish_version": target.publish_version,
                    "latest": target.latest,
                    "payload": {"route": route, "body": shaped},
                    "accepted_at": time.time(),
                    "telemetry_tags": target.telemetry_tags,
                }
            )
            head = await anext(chunks)
            status = head["status"]
            if status < 400 and shaped.get("stream"):
                return ClosingStreamingResponse(
                    _relay_events(chunks),
                    cleanup=chunks.aclose,
                    status_code=status,
                    media_type=head["content_type"],
                )
            content = b"".join([chunk async for chunk in chunks])
        except Exception as exc:
            return openai_exception(exc)
        if status >= 400:
            return error_response(status, openai_error_body(status, content))
        if capture is not None:
            # A client that gave up never sees this turn, so it is not on its path.
            if await request.is_disconnected():
                return Response(status_code=499)
            try:
                response = json.loads(content)
                turn = captured_turn(shaped, response, omitted)
                await openai_captures.append(capture, turn)
            except Exception as exc:
                logging.getLogger(__name__).exception("capture %s failed", capture)
                failed = openai_error(500, f"capture failed: {exc}", "capture_failed")
                failed.headers["x-should-retry"] = "false"
                return failed
            content = json.dumps(response).encode()
        return Response(content, status_code=status, media_type=head["content_type"])

    def captures() -> OpenAICaptures:
        if openai_captures is None:
            raise HTTPException(404, "this deployment does not capture requests")
        return openai_captures

    @app.get(f"{OPENAI_PREFIX}/captures/{{capture}}")
    async def read_capture(capture: str) -> Response:
        try:
            turns = await captures().read(capture_id(capture))
        except Exception as exc:
            return openai_exception(exc)
        content = await asyncio.to_thread(json.dumps, {"id": capture, "turns": turns})
        return Response(content, media_type="application/json")

    @app.delete(f"{OPENAI_PREFIX}/captures/{{capture}}")
    async def delete_capture(capture: str) -> Response:
        try:
            await captures().delete(capture_id(capture))
        except Exception as exc:
            return openai_exception(exc)
        return Response(status_code=204)

    @app.post(f"{OPENAI_PREFIX}/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await openai_route("chat/completions", request)

    @app.post(f"{OPENAI_PREFIX}/completions")
    async def completions(request: Request) -> Response:
        return await openai_route("completions", request)

    @app.post("/api/v1/unload_model")
    async def unload_model(body: ModelIdBody) -> dict[str, str]:
        request_id = await control_plane.unload_model(body.model_id)
        return {"request_id": request_id, "model_id": body.model_id}

    @app.post("/api/v1/get_info")
    async def get_info(body: ModelIdBody) -> dict[str, object]:
        model = await control_plane.get_model(body.model_id)
        spec = model.spec if isinstance(model.spec, dict) else {}
        lora_config = spec.get("lora_config") or {}
        parameterization = spec.get("parameterization") or {"type": "lora"}
        return {
            "type": "get_info",
            "model_id": model.model_id,
            "model_data": {"model_name": spec.get("base_model")},
            "model_name": spec.get("base_model"),
            "is_lora": parameterization["type"] == "lora",
            "lora_rank": lora_config.get("rank"),
            "parameterization": parameterization,
        }

    def operation_route(kind: OperationKind) -> None:
        @app.post(f"/api/v1/{kind.value}")
        async def submit_operation(body: OperationEnvelope) -> dict[str, str]:
            mark(
                f"cp.{kind.value}.received", model_id=body.model_id, seq_id=body.seq_id
            )
            engine = await control_plane.engine_for(body.model_id)
            request_id = await submit_json_operation(
                engine,
                kind,
                body.model_dump(mode="json"),
            )
            mark(
                f"cp.{kind.value}.forwarded",
                request_id=request_id,
                model_id=body.model_id,
            )
            return {"request_id": request_id, "model_id": body.model_id}

    @app.post("/api/v1/load_weights")
    async def load_weights(body: LoadWeightsBody) -> dict[str, str]:
        if body.weights_access_token is not None:
            raise ValueError("weights_access_token is not supported")
        create_via_load = body.session_id is not None or body.model_seq_id is not None
        if create_via_load:
            if (
                body.session_id is None
                or body.model_seq_id is None
                or body.model_id is not None
                or body.seq_id is not None
            ):
                raise ValueError(
                    "session_id and model_seq_id must be provided without model_id and seq_id"
                )
            creation = await control_plane.create_model_from_checkpoint(
                session_id=body.session_id,
                model_seq_id=body.model_seq_id,
                path=body.path,
                base_model=body.base_model,
                user_metadata=body.user_metadata,
                optimizer=body.optimizer,
                definition_ids={d.definition_id for d in await routes.definitions()},
            )
            return {
                "request_id": creation.request_id,
                "model_id": creation.model.model_id,
            }
        if body.model_id is None or body.seq_id is None:
            raise ValueError("model_id and seq_id are required")
        engine = await control_plane.engine_for(body.model_id)
        body.path = control_plane.resolve_checkpoint_path(body.path)
        request_id = await engine.load_weights(
            body.model_dump(mode="json", exclude_none=True)
        )
        return {"request_id": request_id, "model_id": body.model_id}

    @app.post("/api/v1/weights_info")
    async def weights_info(body: WeightsInfoBody) -> dict[str, object]:
        if "/external_weights/" in body.tinker_path and external_weights is not None:
            artifact = await control_plane.get_sampler_artifact(body.tinker_path)
            config = b"".join(
                [
                    chunk
                    async for chunk in external_weights.read_external_weights(
                        artifact, "adapter_config.json"
                    )
                ]
            )
            return {
                "base_model": artifact.base_model,
                "is_lora": True,
                "lora_rank": json.loads(config).get("r"),
            }
        metadata = await control_plane.checkpoint_metadata(body.tinker_path)
        parameterization = metadata["parameterization"]
        lora_config = metadata["lora_config"]
        assert isinstance(parameterization, dict)
        assert lora_config is None or isinstance(lora_config, dict)
        return {
            "base_model": metadata["base_model"],
            "is_lora": parameterization["type"] == "lora",
            "lora_rank": lora_config.get("rank") if lora_config else None,
            "train_unembed": (
                lora_config.get("train_unembed") if lora_config else None
            ),
            "train_mlp": lora_config.get("train_mlp") if lora_config else None,
            "train_attn": lora_config.get("train_attn") if lora_config else None,
        }

    @app.post("/api/v1/save_weights_for_sampler")
    async def save_weights_for_sampler(
        body: SaveWeightsForSamplerBody,
    ) -> dict[str, str]:
        mark(
            "cp.save_weights_for_sampler.received",
            model_id=body.model_id,
            seq_id=body.seq_id,
        )
        request_id = await control_plane.submit_sampler_export(
            body.model_dump(mode="json")
        )
        mark(
            "cp.save_weights_for_sampler.forwarded",
            request_id=request_id,
            model_id=body.model_id,
        )
        return {"request_id": request_id, "model_id": body.model_id}

    def external_weights_store() -> ExternalWeightsStore:
        if external_weights is None:
            raise HTTPException(
                status_code=405, detail="external weights are not supported here"
            )
        return external_weights

    @app.post("/api/v1/save_weights_external")
    async def save_weights_external(body: SaveWeightsExternalBody) -> dict[str, str]:
        external_weights_store()
        if body.age_encryption_recipients:
            raise ValueError("age_encryption_recipients is not supported")
        model = await control_plane.get_model(body.model_id)
        if parse_model_spec(model.spec).parameterization != "lora":
            raise ValueError("save_weights_external supports LoRA models only")
        request_id = await control_plane.submit_sampler_export(
            {
                "model_id": body.model_id,
                "seq_id": body.seq_id,
                "path": body.path,
                "ttl_seconds": body.ttl_seconds,
                "external": True,
            }
        )
        return {"request_id": request_id, "model_id": body.model_id}

    @app.get(
        "/api/v1/training_runs/{training_run_id}/checkpoints/{checkpoint_id:path}/external_weights_urls"
    )
    async def external_weights_urls(
        training_run_id: str, checkpoint_id: str, request: Request
    ) -> dict[str, object]:
        store = external_weights_store()
        if not checkpoint_id.startswith("external_weights/"):
            raise ValueError("only external_weights checkpoints have download URLs")
        path = f"tinker://{training_run_id}/{checkpoint_id}"
        artifact = await control_plane.get_sampler_artifact(path)
        files = await store.external_weights_files(artifact)
        expires = time.time() + EXTERNAL_WEIGHTS_URL_TTL_S
        if artifact.expires_at is not None:
            expires = min(expires, artifact.expires_at)
        base = str(request.base_url).rstrip("/") + EXTERNAL_WEIGHTS_FILES_PREFIX
        claims = {"path": path, "expires": expires}
        return {
            "urls": {
                name: base
                + sign_download(signing_key, {**claims, "file": name, "size": size})
                for name, size in files.items()
            },
            "expires": datetime.fromtimestamp(expires, UTC).isoformat(),
        }

    @app.get(EXTERNAL_WEIGHTS_FILES_PREFIX + "{token}")
    async def external_weights_file(token: str) -> StreamingResponse:
        store = external_weights_store()
        claims = verify_download(signing_key, token, time.time())
        artifact = await control_plane.get_sampler_artifact(claims["path"])
        return StreamingResponse(
            store.read_external_weights(artifact, claims["file"]),
            media_type="application/octet-stream",
            # Without an explicit encoding Modal's proxy compresses the body
            # and drops Content-Length.
            headers={
                "Content-Length": str(claims["size"]),
                "Content-Encoding": "identity",
            },
        )

    @app.post("/api/v1/forward_backward")
    async def forward_backward(request: Request) -> dict[str, str]:
        body = await request.body()
        mark(
            "cp.forward_backward.received",
            bytes=len(body),
            encoding=request.headers.get("content-encoding", "identity"),
        )
        content_type = request.headers.get("content-type", "application/json")
        encoding = request.headers.get("content-encoding", "identity")
        decoded_bytes, identity = await asyncio.to_thread(
            _training_envelope, body, content_type, encoding
        )
        mark("cp.forward_backward.decompressed", bytes=decoded_bytes)
        model_id = identity["model_id"]
        engine = await control_plane.engine_for(model_id)
        # Forward compressed; decompressed replay batches reach hundreds of MB.
        request_id = await engine.forward_backward(body, content_type, encoding)
        mark("cp.forward_backward.forwarded", request_id=request_id, model_id=model_id)
        return {"request_id": request_id, "model_id": model_id}

    for kind in JSON_OPERATIONS:
        if kind not in {
            OperationKind.LOAD_WEIGHTS,
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
        }:
            operation_route(kind)

    @app.post("/api/v1/retrieve_future")
    async def retrieve_future(body: RetrieveFutureBody, request: Request) -> Response:
        sampled = not body.request_id.startswith("sample-")
        if sampled:
            mark("cp.retrieve.begin", request_id=body.request_id)
        resolution = await control_plane.retrieve(
            body.request_id,
            timeout=retrieve_window,
        )
        response = None
        if resolution.status == FutureResolutionStatus.COMPLETE:
            result = resolution.result
            accepts_protobuf = PROTOBUF_MEDIA_TYPE in request.headers.get("accept", "")
            if isinstance(result, EncodedResult):
                if accepts_protobuf:
                    response = Response(result.body, media_type=PROTOBUF_MEDIA_TYPE)
                else:
                    result = await asyncio.to_thread(result.to_json)
            elif accepts_protobuf and isinstance(result, dict):
                encoded = encode_result(result)
                if encoded is not None:
                    response = Response(encoded, media_type=PROTOBUF_MEDIA_TYPE)
            if response is None:
                response = JSONResponse(result)
        if sampled:
            fields: dict[str, object] = {"status": resolution.status.value}
            if (
                request_timing_enabled()
                and resolution.status == FutureResolutionStatus.COMPLETE
            ):
                fields["bytes"] = len(response.body)
            mark("cp.retrieve.end", request_id=body.request_id, **fields)
        if resolution.status == FutureResolutionStatus.PENDING:
            content = {
                "type": "try_again",
                "request_id": body.request_id,
                "queue_state": "active",
            }
            if resolution.reason:
                content["queue_state"] = resolution.queue_state
                content["queue_state_reason"] = resolution.reason
            return JSONResponse(status_code=408, content=content)
        if response is not None:
            return response
        if resolution.status == FutureResolutionStatus.RETRYABLE:
            return JSONResponse(
                status_code=410,
                content={
                    "error": "request_lost",
                    "message": resolution.error or "request lost",
                },
            )
        return JSONResponse(
            {
                "error": resolution.error or "request failed",
                "category": resolution.category,
            }
        )

    @app.get("/api/v1/training_runs")
    async def list_training_runs(limit: int = 20, offset: int = 0) -> dict[str, object]:
        runs = await control_plane.training_runs()
        return {
            "training_runs": runs[offset : offset + limit],
            "cursor": {"offset": offset, "limit": limit, "total_count": len(runs)},
        }

    @app.get("/api/v1/training_runs/{training_run_id}")
    async def get_training_run(training_run_id: str) -> dict[str, object]:
        return await control_plane.training_run(training_run_id)

    @app.get("/api/v1/training_runs/{training_run_id}/checkpoints")
    async def list_checkpoints(training_run_id: str) -> dict[str, object]:
        return {
            "checkpoints": [
                control_plane.checkpoint_record(entry)
                for entry in await control_plane.checkpoints(training_run_id)
            ]
        }

    @app.delete(
        "/api/v1/training_runs/{training_run_id}/checkpoints/{checkpoint_id:path}"
    )
    async def delete_checkpoint(training_run_id: str, checkpoint_id: str) -> None:
        await control_plane.remove_checkpoint(training_run_id, checkpoint_id)

    @app.get(
        "/api/v1/training_runs/{training_run_id}/checkpoints/{checkpoint_id:path}/archive"
    )
    async def get_checkpoint_archive_url(
        training_run_id: str, checkpoint_id: str
    ) -> None:
        entry = await control_plane.checkpoint(training_run_id, checkpoint_id)
        relative = PurePosixPath(str(entry["path"])).relative_to(
            control_plane.checkpoint_root
        )
        raise HTTPException(
            status_code=405,
            detail=(
                "archive downloads are not served; copy the checkpoint directly with "
                f"`modal volume get {checkpoint_volume} /{relative} <dest>`"
            ),
        )

    return app
