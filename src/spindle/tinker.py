"""Spindle extensions to Tinker SamplingClient builders with duck-typed stability info."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import dataclasses
import inspect
import os
import re
import time
from types import TracebackType
from typing import Literal
from urllib.parse import urlparse

import tinker
from tinker import (
    SamplingClient as TinkerSamplingClient,
    ServiceClient as TinkerServiceClient,
    TrainingClient as TinkerTrainingClient,
    types,
)
from tinker.lib.api_future_impl import _APIFuture
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tinker.lib.retry_handler import RetryConfig

from .stability import (
    StabilityInfo,
    StabilityRequest,
    parse_stability_request,
    serialize_stability_request,
    stability_request_is_active,
)

SamplingClientKind = Literal["snapshot", "inflight"]

_API_FUTURE_ACCEPTS_POLLER = (
    "futures_poller" in inspect.signature(_APIFuture.__init__).parameters
)
_PROXY_AUTH_API_KEY = "tml-modal-proxy-auth"
_MODAL_PROXY_ENV_PAIRS = (
    ("MODAL_PROXY_KEY", "MODAL_PROXY_SECRET"),
    ("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"),
)
_MODAL_ENVIRONMENT_ENV_VARS = ("MODAL_ENVIRONMENT_NAME", "MODAL_ENVIRONMENT")
_TRUSTED_MODAL_SUFFIXES = (".modal.run", ".modal.direct")
_PROXY_HEADER_NAMES = frozenset({"modal-key", "modal-secret", "modal-environment-name"})
_DNS_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            stripped = value.strip()
            if stripped:
                return stripped
    return None


def _resolve_base_url(base_url: object) -> str | None:
    if base_url is not None:
        raw = str(base_url).strip()
        if raw:
            return raw
    return _first_env("TINKER_BASE_URL")


def _header_param_name(client_cls: type[object]) -> str:
    params = inspect.signature(client_cls.__init__).parameters
    if "default_headers_overrides" in params:
        return "default_headers_overrides"
    return "default_headers"


def _is_trusted_modal_origin(url: str) -> bool:
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        return False
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if not parsed.netloc or "@" in parsed.netloc or "\\" in parsed.netloc:
        return False
    if port not in (None, 443):
        return False
    raw_host = (parsed.hostname or "").lower()
    if not raw_host:
        return False
    hostname = raw_host.removesuffix(".")
    if not any(hostname.endswith(suffix) for suffix in _TRUSTED_MODAL_SUFFIXES):
        return False
    labels = hostname.split(".")
    return len(labels) >= 3 and all(_DNS_LABEL_RE.fullmatch(label) for label in labels)


def _resolve_ambient_proxy_credentials() -> tuple[str, str] | None:
    for key_var, secret_var in _MODAL_PROXY_ENV_PAIRS:
        key = _first_env(key_var)
        secret = _first_env(secret_var)
        if key is not None or secret is not None:
            if not key or not secret:
                raise ValueError(
                    f"Modal proxy authentication requires both {key_var} and {secret_var} "
                    "to be set together"
                )
            return key, secret
    return None


def modal_proxy_headers(
    *,
    modal_key: str | None = None,
    modal_secret: str | None = None,
    modal_environment: str | None = None,
    allow_env_credentials: bool = True,
) -> dict[str, str]:
    """Build Modal proxy auth headers from explicit values or MODAL_PROXY_* env vars."""
    if modal_key is not None and not modal_key.strip():
        raise ValueError("modal_key must be non-empty when provided")
    if modal_secret is not None and not modal_secret.strip():
        raise ValueError("modal_secret must be non-empty when provided")

    explicit_creds = modal_key is not None or modal_secret is not None
    if explicit_creds:
        if modal_key is None or modal_secret is None:
            raise ValueError(
                "Both modal_key and modal_secret must be provided when passing explicit "
                "Modal proxy credentials"
            )
        key = modal_key.strip()
        secret = modal_secret.strip()
    else:
        ambient = (
            _resolve_ambient_proxy_credentials() if allow_env_credentials else None
        )
        if ambient is None:
            if not allow_env_credentials:
                raise ValueError(
                    "Explicit modal_key and modal_secret are required when "
                    "allow_env_credentials=False"
                )
            raise ValueError(
                "Modal proxy authentication requires both modal_key "
                "(or MODAL_PROXY_KEY / MODAL_PROXY_TOKEN_ID) and modal_secret "
                "(or MODAL_PROXY_SECRET / MODAL_PROXY_TOKEN_SECRET)"
            )
        key, secret = ambient

    if modal_environment is not None:
        env: str | None = modal_environment.strip()
        if not env:
            raise ValueError("modal_environment must be non-empty when provided")
    elif not explicit_creds and allow_env_credentials:
        env = _first_env(*_MODAL_ENVIRONMENT_ENV_VARS)
    else:
        env = None

    headers = {"Modal-Key": key, "Modal-Secret": secret}
    if env:
        headers["Modal-Environment-Name"] = env
    return headers


def _header_value(headers: Mapping[object, object], name: str) -> str | None:
    target = name.lower()
    matched: str | None = None
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == target and isinstance(value, str):
            stripped = value.strip()
            if stripped:
                matched = stripped
    return matched


def _apply_modal_proxy_auth(
    kwargs: Mapping[str, object],
    *,
    modal_key: str | None = None,
    modal_secret: str | None = None,
    modal_environment: str | None = None,
    header_param: str | None = None,
) -> dict[str, object]:
    explicit_modal = any(
        value is not None for value in (modal_key, modal_secret, modal_environment)
    )
    has_ambient_proxy = any(
        _first_env(name) is not None for pair in _MODAL_PROXY_ENV_PAIRS for name in pair
    )
    if not explicit_modal and not has_ambient_proxy:
        return dict(kwargs)

    effective_url = _resolve_base_url(kwargs.get("base_url"))
    is_trusted_modal = effective_url is not None and _is_trusted_modal_origin(
        effective_url
    )
    if not explicit_modal and not is_trusted_modal:
        return dict(kwargs)

    if effective_url is None:
        raise ValueError(
            "base_url (or TINKER_BASE_URL) is required when using Modal proxy authentication"
        )

    resolved = dict(kwargs)
    resolved["base_url"] = effective_url

    raw_default_headers = resolved.pop("default_headers", None)
    raw_override_headers = resolved.pop("default_headers_overrides", None)
    if raw_default_headers is not None and raw_override_headers is not None:
        raise ValueError(
            "Pass at most one of default_headers or default_headers_overrides"
        )
    if raw_override_headers is not None:
        raw_headers_name = "default_headers_overrides"
        raw_headers = raw_override_headers
    else:
        raw_headers_name = "default_headers"
        raw_headers = raw_default_headers

    if raw_headers is None:
        existing_headers: dict[object, object] = {}
    elif isinstance(raw_headers, Mapping):
        existing_headers = dict(raw_headers)
    else:
        raise TypeError(f"{raw_headers_name} must be a mapping")

    effective_key = (
        modal_key
        if modal_key is not None
        else _header_value(existing_headers, "Modal-Key")
    )
    effective_secret = (
        modal_secret
        if modal_secret is not None
        else _header_value(existing_headers, "Modal-Secret")
    )
    effective_environment = (
        modal_environment
        if modal_environment is not None
        else _header_value(existing_headers, "Modal-Environment-Name")
    )

    if not is_trusted_modal and (effective_key is None or effective_secret is None):
        raise ValueError(
            "Custom base_url requires explicit modal_key and modal_secret "
            "(ambient MODAL_PROXY_* env vars are only sent to trusted HTTPS Modal origins)"
        )

    proxy_headers = modal_proxy_headers(
        modal_key=effective_key,
        modal_secret=effective_secret,
        modal_environment=effective_environment,
        allow_env_credentials=is_trusted_modal,
    )

    merged_headers: dict[object, object] = {
        key: value
        for key, value in existing_headers.items()
        if not (isinstance(key, str) and key.lower() in _PROXY_HEADER_NAMES)
    }
    merged_headers.update(proxy_headers)
    target_param = header_param or _header_param_name(TinkerServiceClient)
    resolved[target_param] = merged_headers

    api_key = resolved.get("api_key")
    has_api_key = bool(api_key.strip()) if isinstance(api_key, str) else bool(api_key)
    if not has_api_key and _first_env("TINKER_API_KEY") is None:
        resolved["api_key"] = _PROXY_AUTH_API_KEY

    return resolved


def _unwrap_client(client: object) -> TinkerSamplingClient:
    # tinker >= 0.38 returns BackcompatSamplingClientFuture which subclasses SamplingClient.
    result_fn = getattr(client, "result", None)
    if callable(result_fn):
        return result_fn()
    return client


async def _unwrap_client_async(client: object) -> TinkerSamplingClient:
    result_async_fn = getattr(client, "result_async", None)
    if callable(result_async_fn):
        return await result_async_fn()
    return _unwrap_client(client)


def _attach_sequence_ids(
    response: types.SampleResponse,
    sequence_ids: list[str] | None,
) -> types.SampleResponse:
    if not sequence_ids:
        return response
    if len(sequence_ids) != len(response.sequences):
        raise RuntimeError(
            f"expected {len(response.sequences)} sequence IDs, got {len(sequence_ids)}"
        )
    updated = [
        dataclasses.replace(seq, sequence_id=seq_id)
        for seq, seq_id in zip(response.sequences, sequence_ids, strict=True)
    ]
    return dataclasses.replace(response, sequences=updated)


class StabilitySamplingClient:
    """Wraps a Tinker SamplingClient to send duck-typed record_stability_info."""

    def __init__(
        self,
        client: TinkerSamplingClient,
        *,
        record_stability_info: StabilityRequest = False,
    ) -> None:
        self._client = _unwrap_client(client)
        self._record_stability_info = parse_stability_request(record_stability_info)
        self._wire_stability = serialize_stability_request(record_stability_info)

    def __getattr__(self, name: str) -> object:
        # Guard private/dunder lookups so pickle/copy never recurse before _client exists.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._client, name)

    @property
    def record_stability_info(self) -> bool | StabilityInfo | None:
        return self._record_stability_info

    def sample(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        sampling_params: types.SamplingParams,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        *,
        routed_experts_start_len: int | None = None,
    ) -> AwaitableConcurrentFuture[types.SampleResponse]:
        if not stability_request_is_active(self._wire_stability):
            if routed_experts_start_len is not None:
                raise ValueError(
                    "routed_experts_start_len requires record_stability_info to be enabled"
                )
            return self._client.sample(
                prompt=prompt,
                num_samples=num_samples,
                sampling_params=sampling_params,
                include_prompt_logprobs=include_prompt_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
            )

        wire_stability = self._wire_stability
        if routed_experts_start_len is not None:
            if self._wire_stability is True:
                validated = StabilityInfo(
                    routed_experts_start_len=routed_experts_start_len
                )
                if validated.routed_experts_start_len:
                    raise ValueError(
                        "routed_experts_start_len requires explicit "
                        "StabilityInfo(routed_experts=True, ...), not bare "
                        "record_stability_info=True"
                    )
            elif isinstance(self._record_stability_info, StabilityInfo):
                per_call = StabilityInfo.model_validate(
                    {
                        **self._record_stability_info.model_dump(),
                        "routed_experts_start_len": routed_experts_start_len,
                    }
                )
                wire_stability = serialize_stability_request(per_call)

        client = self._client

        async def _run() -> types.SampleResponse:
            # Mirror Tinker >= 0.40 SamplingClient._sample_async_impl lifecycle.
            join_fn = getattr(client, "_join_sampling_session", None)
            if getattr(client, "_cloned_sampler_id", None) is None and callable(
                join_fn
            ):
                await join_fn()

            estimated_bytes = client.holder.estimate_bytes_count_in_model_input(prompt)
            seq_id = client._request_id_counter
            client._request_id_counter += 1
            started = time.time()
            request = types.SampleRequest(
                sampling_session_id=client._sampling_session_id,
                seq_id=seq_id,
                num_samples=num_samples,
                prompt=prompt,
                sampling_params=sampling_params,
                prompt_logprobs=include_prompt_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
            )
            body = {
                **request.model_dump(exclude_none=True, mode="json"),
                "record_stability_info": wire_stability,
            }

            async def _send_once() -> types.UntypedAPIFuture | None:
                try:
                    with client.holder.aclient(ClientConnectionPoolType.SAMPLE) as api:
                        return await api.post(
                            "/api/v1/asample",
                            body=body,
                            cast_to=types.UntypedAPIFuture,
                        )
                except tinker.APIStatusError as exc:
                    should_pause = getattr(
                        client.holder, "_should_pause_on_billing", None
                    )
                    if exc.status_code == 429 or (
                        callable(should_pause)
                        and should_pause(exc.status_code, exc.message)
                    ):
                        return None
                    raise

            execute_with_retries = getattr(client.holder, "execute_with_retries", None)
            get_poller = getattr(client, "_get_futures_poller", None)

            try:
                async with client.holder.sample_dispatch_rate_limit(estimated_bytes):
                    while True:
                        backoff_until = getattr(
                            client.holder, "_sample_backoff_until", None
                        )
                        if (
                            backoff_until is not None
                            and time.monotonic() < backoff_until
                        ):
                            await asyncio.sleep(
                                min(1.0, backoff_until - time.monotonic())
                            )
                            continue

                        if callable(execute_with_retries):
                            future = await execute_with_retries(_send_once)
                        else:
                            future = await _send_once()
                        if future is not None:
                            break
                        backoff_s = 1.0 if estimated_bytes <= 128 * 1024 else 5.0
                        client.holder._sample_backoff_until = (
                            time.monotonic() + backoff_s
                        )

                future_kwargs: dict[str, object] = {}
                if _API_FUTURE_ACCEPTS_POLLER and callable(get_poller):
                    future_kwargs["futures_poller"] = get_poller()
                response = await _APIFuture(
                    types.SampleResponse,
                    client.holder,
                    future,
                    request_start_time=started,
                    request_type="Sample",
                    queue_state_observer=client,
                    **future_kwargs,
                ).result_async()
            except asyncio.CancelledError:
                poller = get_poller() if callable(get_poller) else None
                drain = getattr(poller, "drain_after_cancel", None)
                if callable(drain):
                    drain()
                raise
            return _attach_sequence_ids(
                response, getattr(future, "sample_sequence_ids", None)
            )

        return client.holder.run_coroutine_threadsafe(_run())

    async def sample_async(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        sampling_params: types.SamplingParams,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        *,
        routed_experts_start_len: int | None = None,
    ) -> types.SampleResponse:
        if not stability_request_is_active(self._wire_stability):
            if routed_experts_start_len is not None:
                raise ValueError(
                    "routed_experts_start_len requires record_stability_info to be enabled"
                )
            return await self._client.sample_async(
                prompt=prompt,
                num_samples=num_samples,
                sampling_params=sampling_params,
                include_prompt_logprobs=include_prompt_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
            )
        return await self.sample(
            prompt=prompt,
            num_samples=num_samples,
            sampling_params=sampling_params,
            include_prompt_logprobs=include_prompt_logprobs,
            topk_prompt_logprobs=topk_prompt_logprobs,
            routed_experts_start_len=routed_experts_start_len,
        ).result_async()


SamplingClient = StabilitySamplingClient


class TrainingClient:
    """Drop-in TrainingClient wrapper supporting Spindle-exclusive StabilityInfo capture."""

    def __init__(self, client: TinkerTrainingClient) -> None:
        self._client = client

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._client, name)

    def save_weights_and_get_sampling_client(
        self,
        name: str | None = None,
        retry_config: RetryConfig | None = None,
        record_stability_info: StabilityRequest = False,
        kind: SamplingClientKind | None = None,
    ) -> StabilitySamplingClient:
        return save_weights_and_get_sampling_client(
            self._client,
            name=name,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
            kind=kind,
        )

    async def save_weights_and_get_sampling_client_async(
        self,
        name: str | None = None,
        retry_config: RetryConfig | None = None,
        record_stability_info: StabilityRequest = False,
        kind: SamplingClientKind | None = None,
    ) -> StabilitySamplingClient:
        return await save_weights_and_get_sampling_client_async(
            self._client,
            name=name,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
            kind=kind,
        )


class ServiceClient:
    """Drop-in ServiceClient wrapper supporting Modal proxy auth and StabilityInfo capture.

    Attaches Modal proxy-auth headers automatically for trusted HTTPS Modal origins
    when ``MODAL_PROXY_*`` environment variables are set, or when ``modal_key`` /
    ``modal_secret`` are passed explicitly. Stock Tinker SDK clients already support
    ``record_stability_info=True`` out of the box; use ``spindle.tinker`` when
    requesting Spindle-exclusive stability fields (``routed_experts``,
    ``sampling_mask``, ``sampling_probabilities``).
    """

    def __init__(
        self,
        *args: object,
        modal_key: str | None = None,
        modal_secret: str | None = None,
        modal_environment: str | None = None,
        **kwargs: object,
    ) -> None:
        resolved_kwargs = _apply_modal_proxy_auth(
            kwargs,
            modal_key=modal_key,
            modal_secret=modal_secret,
            modal_environment=modal_environment,
            header_param=_header_param_name(TinkerServiceClient),
        )
        self._client = TinkerServiceClient(*args, **resolved_kwargs)  # ty: ignore[invalid-argument-type]

    def __enter__(self) -> ServiceClient:
        enter = getattr(self._client, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> object:
        exit_fn = getattr(self._client, "__exit__", None)
        if callable(exit_fn):
            return exit_fn(exc_type, exc_val, exc_tb)
        return None

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._client, name)

    def create_sampling_client(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
        retry_config: RetryConfig | None = None,
        record_stability_info: StabilityRequest = False,
    ) -> StabilitySamplingClient:
        return create_sampling_client(
            self._client,
            model_path=model_path,
            base_model=base_model,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )

    async def create_sampling_client_async(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
        retry_config: RetryConfig | None = None,
        record_stability_info: StabilityRequest = False,
    ) -> StabilitySamplingClient:
        return await create_sampling_client_async(
            self._client,
            model_path=model_path,
            base_model=base_model,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )

    def create_lora_training_client(
        self, *args: object, **kwargs: object
    ) -> TrainingClient:
        return TrainingClient(self._client.create_lora_training_client(*args, **kwargs))

    async def create_lora_training_client_async(
        self, *args: object, **kwargs: object
    ) -> TrainingClient:
        return TrainingClient(
            await self._client.create_lora_training_client_async(*args, **kwargs)  # ty: ignore[invalid-argument-type]
        )

    def create_training_client_from_state(
        self, *args: object, **kwargs: object
    ) -> TrainingClient:
        return TrainingClient(
            self._client.create_training_client_from_state(*args, **kwargs)
        )

    async def create_training_client_from_state_async(
        self, *args: object, **kwargs: object
    ) -> TrainingClient:
        return TrainingClient(
            await self._client.create_training_client_from_state_async(*args, **kwargs)  # ty: ignore[invalid-argument-type]
        )

    def create_training_client_from_state_with_optimizer(
        self, *args: object, **kwargs: object
    ) -> TrainingClient:
        return TrainingClient(
            self._client.create_training_client_from_state_with_optimizer(
                *args, **kwargs
            )
        )

    async def create_training_client_from_state_with_optimizer_async(
        self, *args: object, **kwargs: object
    ) -> TrainingClient:
        fn = self._client.create_training_client_from_state_with_optimizer_async
        return TrainingClient(await fn(*args, **kwargs))  # ty: ignore[invalid-argument-type]


def create_sampling_client(
    service: TinkerServiceClient | ServiceClient,
    *,
    model_path: str | None = None,
    base_model: str | None = None,
    retry_config: RetryConfig | None = None,
    record_stability_info: StabilityRequest = False,
) -> StabilitySamplingClient:
    """Create a SamplingClient accepting bool | dict | StabilityInfo."""
    parse_stability_request(record_stability_info)
    raw = service._client if isinstance(service, ServiceClient) else service
    client = _unwrap_client(
        raw.create_sampling_client(
            model_path=model_path,
            base_model=base_model,
            retry_config=retry_config,
        )
    )
    return StabilitySamplingClient(client, record_stability_info=record_stability_info)


async def create_sampling_client_async(
    service: TinkerServiceClient | ServiceClient,
    *,
    model_path: str | None = None,
    base_model: str | None = None,
    retry_config: RetryConfig | None = None,
    record_stability_info: StabilityRequest = False,
) -> StabilitySamplingClient:
    """Async variant of create_sampling_client accepting bool | dict | StabilityInfo."""
    parse_stability_request(record_stability_info)
    raw = service._client if isinstance(service, ServiceClient) else service
    client = await _unwrap_client_async(
        await raw.create_sampling_client_async(
            model_path=model_path,
            base_model=base_model,
            retry_config=retry_config,
        )
    )
    return StabilitySamplingClient(client, record_stability_info=record_stability_info)


def save_weights_and_get_sampling_client(
    training: TinkerTrainingClient | TrainingClient,
    *,
    name: str | None = None,
    retry_config: RetryConfig | None = None,
    record_stability_info: StabilityRequest = False,
    kind: SamplingClientKind | None = None,
) -> StabilitySamplingClient:
    """Save weights and return a SamplingClient accepting bool | dict | StabilityInfo."""
    parse_stability_request(record_stability_info)
    raw = training._client if isinstance(training, TrainingClient) else training
    client = _unwrap_client(
        raw.save_weights_and_get_sampling_client(
            name=name,
            retry_config=retry_config,
            **({} if kind is None else {"kind": kind}),
        )
    )
    return StabilitySamplingClient(client, record_stability_info=record_stability_info)


async def save_weights_and_get_sampling_client_async(
    training: TinkerTrainingClient | TrainingClient,
    *,
    name: str | None = None,
    retry_config: RetryConfig | None = None,
    record_stability_info: StabilityRequest = False,
    kind: SamplingClientKind | None = None,
) -> StabilitySamplingClient:
    """Async variant of save_weights_and_get_sampling_client."""
    parse_stability_request(record_stability_info)
    raw = training._client if isinstance(training, TrainingClient) else training
    client = await _unwrap_client_async(
        await raw.save_weights_and_get_sampling_client_async(
            name=name,
            retry_config=retry_config,
            **({} if kind is None else {"kind": kind}),
        )
    )
    return StabilitySamplingClient(client, record_stability_info=record_stability_info)


__all__ = [
    "SamplingClient",
    "ServiceClient",
    "StabilityInfo",
    "StabilitySamplingClient",
    "TrainingClient",
    "create_sampling_client",
    "create_sampling_client_async",
    "modal_proxy_headers",
    "save_weights_and_get_sampling_client",
    "save_weights_and_get_sampling_client_async",
]
