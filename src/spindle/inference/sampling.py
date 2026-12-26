from __future__ import annotations

import asyncio
import hashlib
import json
import random
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Literal

import httpx

from spindle.deployments import LORA_SYNC_MODES

if TYPE_CHECKING:
    from .native_router import NativeRouter as Router

from spindle.errors import RequestRejected, without_image_data
from spindle.telemetry.sample_stats import SampleAttempt, event_sink, timing_metadata
from spindle.telemetry.http_trace import HTTPTrace
from spindle.stability import (
    CapturePlan,
    CaptureStore,
    StabilityInfo,
    extract_captured_sequence,
    parse_stability_request,
)
from spindle.stability.config import sampling_filter_state

RETRY_INITIAL_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 5.0
TCP_KEEPALIVE_OPTIONS = (
    (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    # TCP configs validated on MacOS and Linux.
    (
        socket.IPPROTO_TCP,
        getattr(socket, "TCP_KEEPIDLE", None) or socket.TCP_KEEPALIVE,
        60,
    ),
    (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 60),
    (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5),
)
GatewayResolver = Callable[[], Awaitable[tuple[str, ...]]]
REMOVED_REPLAY_FLAGS = (
    "return_routed_experts",
    "return_sampling_mask",
    "return_sampling_probabilities",
)
WEIGHT_VERSION_START_HEADER = "x-spindle-weight-version-start"
WEIGHT_VERSION_END_HEADER = "x-spindle-weight-version-end"
ACCEPT_VERSION_HEADERS_HEADER = "x-spindle-accept-version-headers"


def keepalive_transport(**kwargs: Any) -> httpx.AsyncHTTPTransport:
    return httpx.AsyncHTTPTransport(
        socket_options=list(TCP_KEEPALIVE_OPTIONS), **kwargs
    )


async def sample_task(
    task: dict[str, Any],
    gateway: str | GatewayResolver,
    *,
    timeout: float = 3000.0,
    retry_timeout: float = 3000.0,
    data_parallel_size: int = 1,
    context_length: int | None = None,
    context_reserve_tokens: int = 1,
    stop_token_ids_only: bool = False,
    image_token_id: int | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
    headers: dict[str, str] | None = None,
    on_wait: Callable[[], Awaitable[None]] | None = None,
    stats: dict[str, Any] | None = None,
    session_id: str | None = None,
    on_event: Callable[[dict], None] | None = None,
    router: Router | None = None,
    lora_sync_mode: Literal["in_place", "snapshot"] | None = None,
    lora_adapters_root: str | None = None,
    capture_store: CaptureStore | None = None,
    capture_num_layers: int | None = None,
    capture_experts_per_token: int | None = None,
) -> dict[str, Any]:
    if lora_sync_mode is not None and lora_sync_mode not in LORA_SYNC_MODES:
        raise ValueError(
            f"lora_sync_mode must be one of {LORA_SYNC_MODES}, got {lora_sync_mode!r}"
        )
    request = task["payload"]
    try:
        prompt, images = _prompt_tokens(request["prompt"], image_token_id)
        prompt_length = _prompt_length(request["prompt"])
        params = _sampling_params(
            request.get("sampling_params") or {},
            remaining_context=(
                context_length - prompt_length - context_reserve_tokens
                if context_length is not None
                else None
            ),
            stop_token_ids_only=stop_token_ids_only,
        )
        validate_sample_request(request)
    except ValueError as error:
        raise RequestRejected(str(error)) from error
    capture_plan = _capture_plan(task)
    sampling_logprobs_mode = (
        capture_plan.sampling_probabilities_mode
        if capture_plan is not None and capture_plan.sampling_probabilities
        else None
    )
    if sampling_logprobs_mode == "top_k":
        raw_params = request.get("sampling_params") or {}
        is_filtered, _, _, _ = sampling_filter_state(raw_params)
        if is_filtered:
            raise ValueError(
                "sampling_probabilities_mode='top_k' requires unfiltered sampling "
                "(temperature >= 1e-6, top_k == -1, top_p == 1.0, min_p == 0)"
            )
    sglang_capture_flags = {
        "return_routed_experts": bool(capture_plan and capture_plan.routed_experts),
        "return_sampling_mask": bool(
            capture_plan
            and (capture_plan.sampling_mask or capture_plan.sampling_probabilities)
        ),
        "return_sampling_probabilities": bool(
            capture_plan and capture_plan.sampling_probabilities
        ),
    }
    if (
        capture_plan is not None
        and capture_plan.sampling_mask_top_k is not None
        and (params.get("top_k") is None or int(params["top_k"]) <= 0)
    ):
        params["top_k"] = capture_plan.sampling_mask_top_k
    capture_session_id = task.get("session_id") or session_id
    model_id = task.get("model_id")
    version = task.get("publish_version")
    latest = bool(task.get("latest"))
    num_samples = int(request.get("num_samples", 1))
    prompt_logprobs = bool(request.get("prompt_logprobs"))
    topk_prompt_logprobs = int(request.get("topk_prompt_logprobs") or 0)
    last_n = request.get("prompt_logprobs_last_n")
    # SGLang leaves the first scored position empty, so start one token early.
    logprob_start_len = prompt_length - last_n - 1 if last_n else 0
    routed_experts_start_len = (
        capture_plan.routed_experts_start_len
        if capture_plan is not None and capture_plan.routed_experts
        else 0
    )
    if routed_experts_start_len > prompt_length:
        raise ValueError(
            f"routed_experts_start_len ({routed_experts_start_len}) exceeds "
            f"prompt length ({prompt_length})"
        )
    if data_parallel_size < 1:
        raise ValueError("data_parallel_size must be positive")
    request_id = str(task["request_id"])
    cache_affinity_id = _cache_affinity_id(task)
    routing_session_id = (
        cache_affinity_id
        or session_id
        or _conversation_affinity_id(task, prompt)
        or request_id
    )
    routed_dp_rank = (
        int.from_bytes(
            hashlib.sha256(routing_session_id.encode()).digest()[:8],
            "big",
        )
        % data_parallel_size
    )
    headers = dict(headers or {})
    if api_key:
        headers["x-api-key"] = api_key

    sequence_stats = [{} for _ in range(num_samples)]
    trace_attrs = {
        "request_id": str(task["request_id"]),
        "sampling_session_id": task.get("sampling_session_id"),
    }
    emit = event_sink(task, on_event)

    if client is not None and transport is not None:
        raise ValueError("pass either client or transport")
    client_context = (
        nullcontext(client)
        if client is not None
        else httpx.AsyncClient(
            timeout=timeout,
            trust_env=False,
            transport=transport or keepalive_transport(),
            headers=headers,
        )
    )
    # Latest sessions route by the version they were created at: the
    # version the trainer just published for that sampling client.
    if model_id is None or version is None:
        router = None
    async with client_context as active_client:
        outputs = await asyncio.gather(
            *(
                _sample_one(
                    active_client,
                    prompt,
                    images,
                    params,
                    model_id=model_id,
                    version=version,
                    latest=latest,
                    index=index,
                    request_id=request_id,
                    routing_session_id=routing_session_id,
                    cache_affinity_id=cache_affinity_id,
                    routed_dp_rank=routed_dp_rank,
                    replay_flags=sglang_capture_flags,
                    sampling_logprobs_mode=sampling_logprobs_mode,
                    routed_experts_start_len=routed_experts_start_len,
                    capture_spec=(
                        {
                            "session_id": capture_session_id,
                            "sequence_id": f"{request_id}:{index}",
                            "plan": capture_plan.to_wire_dict(),
                            "temperature": float(params.get("temperature", 1.0)),
                        }
                        if capture_plan is not None and capture_session_id
                        else None
                    ),
                    prompt_logprobs=prompt_logprobs and index == 0,
                    topk_prompt_logprobs=(topk_prompt_logprobs if index == 0 else 0),
                    logprob_start_len=logprob_start_len,
                    retry_timeout=retry_timeout,
                    gateway=gateway,
                    on_wait=on_wait,
                    stats=sequence_stats[index],
                    on_event=emit,
                    trace_attrs=trace_attrs,
                    base_headers=headers,
                    request_timeout=timeout,
                    router=router,
                    lora_sync_mode=lora_sync_mode,
                    lora_adapters_root=lora_adapters_root,
                    capture_store=capture_store,
                    capture_num_layers=capture_num_layers,
                    capture_experts_per_token=capture_experts_per_token,
                )
                for index in range(num_samples)
            )
        )

    if images:
        expanded = (outputs[0].get("meta_info") or {}).get("prompt_tokens")
        if expanded != prompt_length:
            raise RequestRejected(
                f"the images' expected_tokens make this prompt {prompt_length} tokens, "
                f"but this model encodes it as {expanded}"
            )
    sequences = [_sequence(output) for output in outputs]
    if stats is not None:
        meta = outputs[0].get("meta_info") or {}
        version_start, version_end = _parse_weight_version_range(meta)
        if (
            lora_sync_mode == "snapshot"
            and model_id is not None
            and version is not None
            and (version_start is None or version_start < 0)
        ):
            version_start = version_end = int(version)
        stats.update(sequence_stats[0])
        stats["sequence_stats"] = sequence_stats
        stats["wait_s"] = sum(row.get("wait_s", 0.0) for row in sequence_stats)
        stats["reroutes"] = sum(row.get("reroutes", 0) for row in sequence_stats)
        stats.update(
            prompt_tokens=prompt_length,
            prefill_tokens=prompt_length * num_samples,
            cached_prompt_tokens=sum(
                int((output.get("meta_info") or {}).get("cached_tokens") or 0)
                for output in outputs
            ),
            generated_tokens=sum(len(sequence["tokens"]) for sequence in sequences),
            version_served_start=version_start,
            version_served_end=version_end,
        )
        if "weight_version" in meta:
            stats["weight_version"] = meta["weight_version"]
        if "weight_versions" in meta:
            stats["weight_versions"] = meta["weight_versions"]
    response: dict[str, Any] = {"type": "sample", "sequences": sequences}
    unscored = [None] * logprob_start_len
    if prompt_logprobs:
        response["prompt_logprobs"] = unscored + _logprobs(
            (outputs[0].get("meta_info") or {}).get("input_token_logprobs")
        )
    if topk_prompt_logprobs:
        response["topk_prompt_logprobs"] = unscored + _topk_logprobs(
            (outputs[0].get("meta_info") or {}).get("input_top_logprobs")
        )
    response["prompt_cache_hit_tokens"] = int(
        (outputs[0].get("meta_info") or {}).get("cached_tokens") or 0
    )
    return response


async def _sample_one(
    client: httpx.AsyncClient,
    prompt: list[int],
    images: list[str],
    params: dict[str, Any],
    *,
    model_id: str | None,
    version: int | None,
    latest: bool,
    index: int,
    request_id: str,
    routing_session_id: str,
    cache_affinity_id: str | None,
    routed_dp_rank: int,
    replay_flags: dict[str, bool],
    sampling_logprobs_mode: str | None = None,
    routed_experts_start_len: int = 0,
    capture_spec: dict[str, Any] | None = None,
    prompt_logprobs: bool,
    topk_prompt_logprobs: int,
    logprob_start_len: int,
    retry_timeout: float,
    gateway: str | GatewayResolver,
    on_wait: Callable[[], Awaitable[None]] | None = None,
    stats: dict[str, Any] | None = None,
    on_event: Callable[[dict], None] = lambda event: None,
    trace_attrs: dict | None = None,
    base_headers: dict | None = None,
    request_timeout: float = 3000.0,
    router: Router | None = None,
    lora_sync_mode: Literal["in_place", "snapshot"] | None = None,
    lora_adapters_root: str | None = None,
    capture_store: CaptureStore | None = None,
    capture_num_layers: int | None = None,
    capture_experts_per_token: int | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "input_ids": prompt,
        "sampling_params": dict(params),
        "return_logprob": True,
        "routed_dp_rank": routed_dp_rank,
    }
    if images:
        body["image_data"] = images
    body.update(
        {
            key: value
            for key, value in replay_flags.items()
            if value and key != "return_sampling_probabilities"
        }
    )
    if replay_flags["return_sampling_probabilities"]:
        body["sampling_logprobs_mode"] = sampling_logprobs_mode or "support"
    if replay_flags["return_routed_experts"]:
        body["routed_experts_start_len"] = routed_experts_start_len
    if capture_spec is not None and capture_store is None:
        body["_spindle_capture"] = capture_spec
    elif capture_spec is not None and capture_spec.get("plan", {}).get(
        "use_output_top_logprobs"
    ):
        # SGLang can return the top 32 without filtering the sampling distribution.
        body.pop("sampling_logprobs_mode", None)
        body.pop("return_sampling_mask", None)
        prompt_top = int(body.get("top_logprobs_num", 0))
        body["top_logprobs_num"] = max(32, prompt_top)
    if cache_affinity_id is not None:
        body["session_id"] = cache_affinity_id
    if prompt_logprobs or topk_prompt_logprobs:
        body["logprob_start_len"] = logprob_start_len
    if topk_prompt_logprobs:
        body["top_logprobs_num"] = topk_prompt_logprobs
    if params.get("seed") is not None:
        body["sampling_params"].pop("seed")
        body["sampling_params"]["sampling_seed"] = int(params["seed"]) + index
    if model_id is not None:
        if version is None:
            raise ValueError("trained-model sampling requires a publish version")
        if lora_sync_mode == "in_place":
            body["lora_path"] = model_id
        elif lora_sync_mode == "snapshot":
            if not lora_adapters_root:
                raise ValueError("snapshot LoRA sampling requires lora_adapters_root")
            lora_name = f"{model_id}/sampler_weights/{int(version)}"
            body["lora_path"] = lora_name
            body["lora_backfill_paths"] = {
                lora_name: f"{lora_adapters_root.rstrip('/')}/{lora_name}"
            }
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    deadline = started_at + retry_timeout
    delay = RETRY_INITIAL_DELAY_SECONDS
    reroute_attempt = 0
    transport_retries = 0
    rejected: set[str] = set()
    waiting_logged = False
    physical_attempt = 0
    while True:
        cause: httpx.TransportError | None = None
        resolved = (
            (gateway.rstrip("/"),) if isinstance(gateway, str) else await gateway()
        )
        gateways = tuple(item for item in resolved if item not in rejected)
        if not gateways:
            reason = "no compatible rollout replicas"
            if index == 0 and not waiting_logged:
                print(
                    "execute_sample route_wait "
                    f"request={request_id} model={model_id} "
                    f"version={version}",
                    flush=True,
                )
                waiting_logged = True
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RuntimeError(
                    f"rollout generate unavailable after {retry_timeout:g}s: {reason}"
                )
            if on_wait is not None:
                await on_wait()
            await _backoff(stats, min(remaining, delay * random.uniform(0.8, 1.2)))
            delay = min(RETRY_MAX_DELAY_SECONDS, delay * 2)
            rejected.clear()
            continue
        waiting_logged = False
        gateway_url = gateways[(index + reroute_attempt) % len(gateways)]
        modal_session_id = routing_session_id
        if reroute_attempt:
            modal_session_id = f"{routing_session_id}:retry-{reroute_attempt}"
        headers = {
            **(base_headers or {}),
            "Modal-Session-ID": modal_session_id,
            ACCEPT_VERSION_HEADERS_HEADER: "1",
        }
        physical_attempt += 1
        observation = SampleAttempt(
            on_event,
            {
                **(trace_attrs or {}),
                "sequence_index": index,
                "attempt_number": physical_attempt,
                "routed_dp_rank": routed_dp_rank,
                "upstream": gateway_url,
                "prompt_tokens": len(prompt),
            },
        )
        body["rid"] = observation.id
        attempt_result = observation.attrs
        try:
            if router is not None:
                dispatched = await router.dispatch(
                    f"{model_id}-v{int(version)}",  # ty: ignore[invalid-argument-type]
                    routing_session_id,
                    request_id=observation.id,
                    body=body,
                    headers=headers,
                    deadline=min(deadline, loop.time() + request_timeout),
                )
                response = dispatched.response
                observation.attrs["selected_replica"] = dispatched.replica
                observation.attrs["routing"] = dispatched.routing
                observation.attrs["routing_wait_s"] = dispatched.routing["wait_s"]
                if stats is not None:
                    stats["wait_s"] = (
                        stats.get("wait_s", 0.0) + dispatched.routing["wait_s"]
                    )
            else:
                response = await client.post(
                    f"{gateway_url}/generate",
                    json=body,
                    headers=headers,
                    timeout=request_timeout,
                    extensions={"trace": HTTPTrace(attempt_result).record},
                )
        except httpx.TransportError as exc:
            attempt_result["error_type"] = type(exc).__name__
            cause = exc
            reason = f"{type(exc).__name__}: {exc}"
            if not isinstance(gateway, str):
                rejected.add(gateway_url)
            reroute_attempt += 1
            transport_retries += 1
            print(
                "execute_sample reroute "
                f"request={request_id} sample={index} attempt={reroute_attempt} "
                f"elapsed_seconds={loop.time() - started_at:.3f} "
                f"upstream={gateway_url} reason={reason}",
                flush=True,
            )
        else:
            attempt_result["http_status"] = response.status_code
            retryable = (
                response.status_code == 409
                or response.status_code >= 500
                or (
                    response.status_code == 404
                    and (router is not None or not isinstance(gateway, str))
                )
                or (lora_sync_mode is not None and _is_missing_adapter_error(response))
            )
            if not retryable:
                if response.status_code == 400:
                    raise RequestRejected(without_image_data(_error_message(response)))
                if response.is_error:
                    raise RuntimeError(
                        f"rollout generate returned {response.status_code}: {response.text[:500]}"
                    )
                result = response.json()
                if not isinstance(result, dict):
                    raise ValueError("SGLang returned a non-object response")
                _apply_weight_version_headers(result, response.headers)
                attempt_result.update(
                    generated_tokens=len(_sequence(result)["tokens"]),
                    **timing_metadata(result.get("meta_info") or {}),
                )
                version_error = (
                    _response_version_error(
                        result,
                        int(version),
                        minimum=latest,
                        lora_sync_mode=lora_sync_mode,
                    )
                    if model_id is not None and version is not None
                    else None
                )
                if version_error is not None:
                    reason = version_error
                    if not isinstance(gateway, str):
                        rejected.add(gateway_url)
                    reroute_attempt += 1
                else:
                    if reroute_attempt and (index == 0 or transport_retries):
                        print(
                            "execute_sample reroute_complete "
                            f"request={request_id} sample={index} attempts={reroute_attempt} "
                            f"transport_retries={transport_retries} elapsed_seconds={loop.time() - started_at:.3f} "
                            f"upstream={gateway_url}",
                            flush=True,
                        )
                    attempt_result["ok"] = True
                    if capture_store is not None and capture_spec is not None:
                        await _store_stability_capture(
                            capture_store,
                            result,
                            prompt,
                            capture_spec,
                            num_layers=capture_num_layers,
                            experts_per_token=capture_experts_per_token,
                        )
                    if stats is not None:
                        stats["reroutes"] = stats.get("reroutes", 0) + reroute_attempt
                        stats["upstream"] = gateway_url
                    return result
            else:
                reason = f"HTTP {response.status_code}: {response.text[:500]}"
                if response.status_code >= 500:
                    if not isinstance(gateway, str):
                        rejected.add(gateway_url)
                    reroute_attempt += 1
                    if index == 0:
                        print(
                            "execute_sample reroute "
                            f"request={request_id} attempt={reroute_attempt} "
                            f"upstream={gateway_url} status={response.status_code} "
                            f"body={response.text[:120]!r}",
                            flush=True,
                        )
        finally:
            observation.finish()
        remaining = deadline - loop.time()
        if remaining <= 0:
            state = "saturated" if reason.startswith("HTTP 503") else "unavailable"
            raise RuntimeError(
                f"rollout {state} after {retry_timeout:g}s: {reason}"
            ) from cause
        if on_wait is not None:
            await on_wait()
        await _backoff(stats, min(remaining, delay * random.uniform(0.8, 1.2)))
        delay = min(RETRY_MAX_DELAY_SECONDS, delay * 2)


OPENAI_RETRY_TIMEOUT_SECONDS = 900.0
OPENAI_RETRY_STATUSES = frozenset({409, 502, 503, 504})


async def openai_task(
    task: dict[str, Any],
    gateway: str,
    *,
    client: httpx.AsyncClient,
    headers: dict[str, str] | None = None,
    context_length: int | None = None,
    context_reserve_tokens: int = 1,
    accepts_images: bool = False,
    timeout: float = 3000.0,
    retry_timeout: float = OPENAI_RETRY_TIMEOUT_SECONDS,
    on_wait: Callable[[], Awaitable[None]] | None = None,
    stats: dict[str, Any] | None = None,
    lora_sync_mode: Literal["in_place", "snapshot"] | None = None,
    lora_adapters_root: str | None = None,
) -> AsyncIterator[dict[str, Any] | bytes]:
    """Forward one OpenAI-compatible request. Yields the status, then the body."""
    if lora_sync_mode is not None and lora_sync_mode not in LORA_SYNC_MODES:
        raise ValueError(
            f"lora_sync_mode must be one of {LORA_SYNC_MODES}, got {lora_sync_mode!r}"
        )
    route = task["payload"]["route"]
    body = dict(task["payload"]["body"])
    _check_chat_media(body.get("messages"), accepts_images)
    model = body.pop("model")
    # SGLang reads "<base>:<adapter>" model names as adapter requests.
    body["model"] = "default"
    stream = bool(body.get("stream"))
    stream_options = body.get("stream_options") or {}
    include_usage = bool(stream_options.get("include_usage"))
    if stream:
        body["stream_options"] = {**stream_options, "include_usage": True}
    gateway = gateway.rstrip("/")
    headers = dict(headers or {})
    budget = (
        context_length - context_reserve_tokens
        if route == "completions"
        and body.get("max_tokens") is None
        and context_length is not None
        else None
    )
    model_id = task.get("model_id")
    if model_id is not None:
        version = int(task["publish_version"])
        if lora_sync_mode == "in_place":
            body["model"] = f"default:{model_id}"
        elif lora_sync_mode == "snapshot":
            if not lora_adapters_root:
                raise ValueError("snapshot LoRA sampling requires lora_adapters_root")
            lora_name = f"{model_id}/sampler_weights/{version}"
            body["model"] = f"default:{lora_name}"
            body["lora_backfill_paths"] = {
                lora_name: f"{lora_adapters_root.rstrip('/')}/{lora_name}"
            }
    loop = asyncio.get_running_loop()
    deadline = loop.time() + retry_timeout
    delay = RETRY_INITIAL_DELAY_SECONDS
    started = False
    while True:
        try:
            if budget is not None:
                prompt = body["prompt"]
                used = len(prompt)
                if isinstance(prompt, str):
                    response = await client.post(
                        f"{gateway}/tokenize", json={"prompt": prompt}, headers=headers
                    )
                    if response.status_code in OPENAI_RETRY_STATUSES:
                        raise _Retry(f"tokenize HTTP {response.status_code}")
                    if response.is_error:
                        raise ValueError(f"tokenize failed: {response.text[:500]}")
                    used = int(response.json()["count"])
                if budget - used <= 0:
                    raise ValueError("prompt leaves no room in the context window")
                body["max_tokens"] = budget - used
                budget = None
            async with client.stream(
                "POST",
                f"{gateway}/v1/{route}",
                json=body,
                headers=headers,
                timeout=timeout,
            ) as response:
                head = {
                    "status": response.status_code,
                    "content_type": response.headers.get(
                        "content-type", "application/json"
                    ),
                }
                if response.status_code in OPENAI_RETRY_STATUSES:
                    content = await response.aread()
                    raise _Retry(f"HTTP {response.status_code}: {content[:500]!r}")
                if response.is_error or not stream:
                    content = await response.aread()
                    if not response.is_error:
                        content = _openai_result(content, model, stats)
                    yield head
                    yield content
                    return
                started = True
                yield head
                async for line in response.aiter_lines():
                    event = _openai_event(line, model, include_usage, stats)
                    if event is not None:
                        yield event
                return
        except _Retry as exc:
            reason = str(exc)
        except httpx.TransportError as exc:
            if started:
                error = {"message": f"{type(exc).__name__}: {exc}", "type": "upstream"}
                yield f"data: {json.dumps({'error': error})}\n\n".encode()
                return
            reason = f"{type(exc).__name__}: {exc}"
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise RuntimeError(
                f"rollout unavailable after {retry_timeout:g}s: {reason}"
            )
        if on_wait is not None:
            await on_wait()
        await _backoff(stats, min(remaining, delay * random.uniform(0.8, 1.2)))
        delay = min(RETRY_MAX_DELAY_SECONDS, delay * 2)


class _Retry(Exception):
    pass


_TEXT_PARTS = frozenset({"text", "thinking", "reasoning", "tool_reference"})


def _check_chat_media(messages: object, accepts_images: bool) -> None:
    """Lets images through only as base64 data; SGLang would fetch a URL or open a path."""
    for message in messages if isinstance(messages, list) else ():
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            kind = part.get("type") if isinstance(part, dict) else None
            if kind in _TEXT_PARTS:
                continue
            if kind != "image_url":
                raise ValueError(f"content parts of type {kind!r} are not supported")
            if not accepts_images:
                raise ValueError("this deployment does not accept image inputs")
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url.startswith("data:image/"):
                raise ValueError(
                    "send images as base64 data URLs, such as data:image/png;base64,..."
                )


def _openai_result(content: bytes, model: str, stats: dict[str, Any] | None) -> bytes:
    try:
        result = json.loads(content)
    except ValueError:
        return content
    if not isinstance(result, dict):
        return content
    _record_usage(stats, result.get("usage"))
    result["model"] = model
    return json.dumps(result).encode()


def _openai_event(
    line: str, model: str, include_usage: bool, stats: dict[str, Any] | None
) -> bytes | None:
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    try:
        event = json.loads(data)
    except ValueError:
        event = None
    if isinstance(event, dict):
        usage = event.get("usage")
        _record_usage(stats, usage)
        if usage and not event.get("choices") and not include_usage:
            return None
        if "model" in event:
            event["model"] = model
        data = json.dumps(event)
    return f"data: {data}\n\n".encode()


def _record_usage(stats: dict[str, Any] | None, usage: Any) -> None:
    if stats is None or not isinstance(usage, dict):
        return
    prompt = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    stats.update(
        prompt_tokens=prompt,
        prefill_tokens=prompt,
        cached_prompt_tokens=int(details.get("cached_tokens") or 0),
        generated_tokens=int(usage.get("completion_tokens") or 0),
    )


async def _backoff(stats: dict[str, Any] | None, seconds: float) -> None:
    if stats is not None:
        stats["wait_s"] = stats.get("wait_s", 0.0) + seconds
    await asyncio.sleep(seconds)


def _cache_affinity_id(task: dict[str, Any]) -> str | None:
    affinity_key = task["payload"].get("cache_affinity_key")
    if affinity_key is None:
        return None
    if (
        not isinstance(affinity_key, str)
        or not affinity_key.strip()
        or len(affinity_key) > 256
    ):
        raise ValueError(
            "cache_affinity_key must be a non-empty string of at most 256 characters"
        )
    sampling_session_id = str(task["sampling_session_id"])
    digest = hashlib.sha256(
        f"{sampling_session_id}\0{affinity_key}".encode()
    ).hexdigest()
    return f"affinity-{digest[:32]}"


CONVERSATION_MARKER_TOKENS = 3
MIN_CONVERSATION_PREFIX_TOKENS = 16


def _conversation_affinity_id(task: dict[str, Any], prompt: list[int]) -> str | None:
    """Route every turn after the first of a multi-turn conversation to one replica."""
    n = CONVERSATION_MARKER_TOKENS
    if len(prompt) < 2 * n:
        return None
    marker = prompt[-n:]
    ends: list[int] = []
    start = 0
    while len(ends) < 2:
        try:
            index = prompt.index(marker[0], start)
        except ValueError:
            break
        if prompt[index : index + n] == marker:
            ends.append(index + n)
        start = index + 1
    if len(ends) < 2 or ends[1] < MIN_CONVERSATION_PREFIX_TOKENS:
        return None
    digest = hashlib.sha256(
        f"{task['sampling_session_id']}\0{task.get('model_id')}\0".encode()
    )
    digest.update(b"".join(token.to_bytes(4, "little") for token in prompt[: ends[1]]))
    return f"conversation-{digest.hexdigest()[:32]}"


async def _store_stability_capture(
    store: CaptureStore,
    body: dict[str, Any],
    input_ids: list[int],
    spec: dict[str, Any],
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
    response_tokens = [
        _token(item) for item in (meta.get("output_token_logprobs") or ())
    ]
    captured = await asyncio.to_thread(
        extract_captured_sequence,
        meta,
        [int(t) for t in input_ids],
        response_tokens,
        session_id=str(spec["session_id"]),
        sequence_id=str(spec["sequence_id"]),
        temperature=float(spec.get("temperature", 1.0)),
        plan=plan,
        num_layers=num_layers,
        experts_per_token=experts_per_token,
        strip_meta=True,
    )
    await store.write_sequence(captured)


def _capture_plan(task: dict[str, Any]) -> CapturePlan | None:
    raw = task.get("capture_plan")
    if raw is None:
        return None
    return CapturePlan.model_validate(raw)


def validate_sample_request(request: dict[str, Any]) -> None:
    for key in REMOVED_REPLAY_FLAGS:
        if request.get(key):
            raise ValueError(
                f"{key} has been removed; pass record_stability_info via "
                "Tinker SDK or spindle.tinker instead"
            )
    parsed_stability = (
        parse_stability_request(request.get("record_stability_info"))
        if "record_stability_info" in request
        else None
    )
    prompt_length: int | None = None

    def _get_prompt_length() -> int:
        nonlocal prompt_length
        if prompt_length is None:
            prompt_length = _prompt_length(request.get("prompt") or {})
        return prompt_length

    if (
        isinstance(parsed_stability, StabilityInfo)
        and parsed_stability.routed_experts_start_len is not None
    ):
        plen = _get_prompt_length()
        if parsed_stability.routed_experts_start_len > plen:
            raise ValueError(
                f"routed_experts_start_len ({parsed_stability.routed_experts_start_len}) "
                f"exceeds prompt length ({plen})"
            )
    if int(request.get("num_samples", 1)) < 1:
        raise ValueError("num_samples must be positive")
    if int(request.get("topk_prompt_logprobs") or 0) < 0:
        raise ValueError("topk_prompt_logprobs must be non-negative")
    # Newer Tinker SDKs send these on every request, so only non-default
    # values are rejected.
    for key in (
        "topk_sample_logprobs",
        "target_prompt_logprobs",
        "prompt_alt_tokens_k",
    ):
        if request.get(key):
            raise ValueError(f"{key} is not supported by Spindle")
    last_n = request.get("prompt_logprobs_last_n")
    if last_n is None:
        return
    if not request.get("prompt_logprobs"):
        raise ValueError("prompt_logprobs_last_n requires prompt_logprobs")
    # Token values are checked by the worker, as for every other request.
    plen = _get_prompt_length()
    if type(last_n) is not int or not 1 <= last_n < plen:
        raise ValueError(
            "prompt_logprobs_last_n must be between 1 and the prompt length minus 1, "
            f"got {last_n} for a {plen}-token prompt"
        )


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
        error = body.get("error", body)
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, TypeError, AttributeError):
        return response.text[:500]


def _prompt_chunks(prompt: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(prompt, dict):
        raise ValueError("prompt must be an object with chunks")
    chunks = list(prompt.get("chunks") or ())
    for chunk in chunks:
        kind = chunk.get("type") if isinstance(chunk, dict) else None
        if kind == "encoded_text":
            if not isinstance(chunk.get("tokens"), list):
                raise ValueError("encoded_text tokens must be integers")
        elif kind == "image":
            expected = chunk.get("expected_tokens")
            if type(expected) is not int or expected < 1:
                raise ValueError(
                    "image chunks in a sampling prompt need expected_tokens"
                )
        else:
            raise ValueError("only encoded_text and image prompt chunks are supported")
    return chunks


def _prompt_length(prompt: dict[str, Any]) -> int:
    """Tokens in the prompt once each image is expanded."""
    return sum(
        chunk["expected_tokens"] if chunk["type"] == "image" else len(chunk["tokens"])
        for chunk in _prompt_chunks(prompt)
    )


def _prompt_tokens(
    prompt: dict[str, Any], image_token_id: int | None = None
) -> tuple[list[int], list[str]]:
    """Prompt tokens with one placeholder per image, and the images as data URLs."""
    tokens: list[int] = []
    images: list[str] = []
    for chunk in _prompt_chunks(prompt):
        if chunk["type"] == "image":
            if image_token_id is None:
                raise ValueError("this deployment does not accept image inputs")
            if chunk.get("format") not in ("png", "jpeg") or not isinstance(
                chunk.get("data"), str
            ):
                raise ValueError("image chunks need base64 png or jpeg data")
            tokens.append(image_token_id)
            images.append(f"data:image/{chunk['format']};base64,{chunk['data']}")
            continue
        values = chunk["tokens"]
        if any(
            isinstance(token, bool) or not isinstance(token, int) for token in values
        ):
            raise ValueError("encoded_text tokens must be integers")
        if image_token_id in values:
            raise ValueError(
                f"encoded_text tokens contain {image_token_id}, which is reserved "
                "for images; send images as image chunks"
            )
        tokens.extend(values)
    return tokens, images


def _sampling_params(
    params: dict[str, Any],
    *,
    remaining_context: int | None = None,
    stop_token_ids_only: bool = False,
) -> dict[str, Any]:
    output = {
        key: params[key]
        for key in ("temperature", "top_k", "top_p", "seed")
        if params.get(key) is not None
    }
    stop = params.get("stop")
    if stop == []:
        output["ignore_eos"] = True
    elif (
        isinstance(stop, list)
        and stop
        and all(
            not isinstance(token, bool) and isinstance(token, int) for token in stop
        )
    ):
        output["stop_token_ids"] = stop
    elif stop is not None:
        if stop_token_ids_only:
            # SGLang matches stop strings by decoding, which needs its tokenizer.
            raise ValueError(
                "this model's sampler runs without a tokenizer; "
                "pass stop sequences as token IDs"
            )
        output["stop"] = stop
    if params.get("max_tokens") is not None:
        output["max_new_tokens"] = int(params["max_tokens"])
    elif remaining_context is not None:
        if remaining_context <= 0:
            raise ValueError("prompt leaves no room in the context window")
        output["max_new_tokens"] = remaining_context
    return output


def _apply_weight_version_headers(
    result: dict[str, Any], headers: httpx.Headers
) -> None:
    start = headers.get(WEIGHT_VERSION_START_HEADER)
    end = headers.get(WEIGHT_VERSION_END_HEADER)
    if start is None or end is None:
        return
    try:
        start_version, end_version = int(start), int(end)
    except ValueError:
        return
    meta = result.get("meta_info")
    if not isinstance(meta, dict):
        meta = {}
        result["meta_info"] = meta
    meta["weight_version_start"] = start_version
    meta["weight_version_end"] = end_version


def _is_missing_adapter_error(response: httpx.Response) -> bool:
    if response.status_code != 400:
        return False
    text = response.text.lower()
    return ("lora" in text or "adapter" in text) and any(
        phrase in text
        for phrase in ("not found", "not loaded", "does not exist", "no such file")
    )


def _parse_int_version(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text and (text.isdigit() or (text.startswith("-") and text[1:].isdigit())):
            return int(text)
    return None


def _parse_weight_version_range(
    source: dict[str, Any],
) -> tuple[int | None, int | None]:
    """Read served version range from sidecar metadata or SGLang native meta_info."""
    start = _parse_int_version(source.get("weight_version_start"))
    end = _parse_int_version(source.get("weight_version_end"))
    if start is not None and end is not None:
        return start, end
    versions = source.get("weight_versions")
    if isinstance(versions, list) and versions:
        parsed = [v for item in versions if (v := _parse_int_version(item)) is not None]
        if parsed:
            return parsed[0], parsed[-1]
    scalar = _parse_int_version(source.get("weight_version"))
    if scalar is not None:
        return scalar, scalar
    return None, None


def _response_version_error(
    response: dict[str, Any],
    expected: int,
    *,
    minimum: bool = False,
    lora_sync_mode: Literal["in_place", "snapshot"] | None = None,
) -> str | None:
    meta = response.get("meta_info")
    source = meta if isinstance(meta, dict) else response
    start, end = _parse_weight_version_range(source)
    if lora_sync_mode == "snapshot":
        # Immutable snapshot directories pin the version by path; SGLang's native
        # weight_version stays at the base engine sentinel (-1) or may be omitted.
        if start is None or end is None or start < 0 or end < 0:
            return None
        if start == end == expected:
            return None
    if isinstance(start, int) and isinstance(end, int):
        if minimum and start >= expected and end >= start:
            return None
        if not minimum and start == end == expected:
            return None
    relation = "at least" if minimum else "exactly"
    return f"rollout generated weight versions {start!r}..{end!r}, expected {relation} {expected}"


def _sequence(output: dict[str, Any]) -> dict[str, Any]:
    meta = output.get("meta_info") or {}
    token_logprobs = meta.get("output_token_logprobs") or ()
    tokens = [_token(item) for item in token_logprobs]
    logprobs = [_logprob(item) for item in token_logprobs]
    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        finish = finish.get("type")
    if finish == "abort":
        raise RuntimeError("SGLang aborted generation; sample is incomplete")
    sequence: dict[str, Any] = {
        "stop_reason": "length" if finish == "length" else "stop",
        "tokens": tokens,
    }
    if logprobs:
        sequence["logprobs"] = logprobs
    return sequence


def _token(item: Any) -> int:
    if isinstance(item, dict):
        return int(item["token_id"])
    return int(item[1])


def _logprob(item: Any) -> float:
    if isinstance(item, dict):
        return float(item["logprob"])
    return float(item[0])


def _logprobs(items: Any) -> list[float | None]:
    if not items:
        return []
    values = []
    for item in items:
        value = (
            None
            if item is None
            else item["logprob"]
            if isinstance(item, dict)
            else item[0]
        )
        values.append(None if value is None else float(value))
    return values


def _topk_logprobs(items: Any) -> list[list[tuple[int, float]] | None]:
    if not items:
        return []
    return [
        None
        if item is None
        else [(_token(candidate), _logprob(candidate)) for candidate in item]
        for item in items
    ]
