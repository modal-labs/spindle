"""Spindle extensions to Tinker SamplingClient builders with duck-typed stability info."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import time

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

_API_FUTURE_ACCEPTS_POLLER = (
    "futures_poller" in inspect.signature(_APIFuture.__init__).parameters
)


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
    ) -> StabilitySamplingClient:
        return save_weights_and_get_sampling_client(
            self._client,
            name=name,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )

    async def save_weights_and_get_sampling_client_async(
        self,
        name: str | None = None,
        retry_config: RetryConfig | None = None,
        record_stability_info: StabilityRequest = False,
    ) -> StabilitySamplingClient:
        return await save_weights_and_get_sampling_client_async(
            self._client,
            name=name,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )


class ServiceClient:
    """Drop-in ServiceClient wrapper supporting Spindle-exclusive StabilityInfo capture.

    Stock Tinker SDK clients already support ``record_stability_info=True`` out of the
    box; use ``spindle.tinker`` when requesting Spindle-exclusive stability fields
    (``routed_experts``, ``sampling_mask``, ``sampling_probabilities``).
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        self._client = TinkerServiceClient(*args, **kwargs)  # ty: ignore[invalid-argument-type]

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
) -> StabilitySamplingClient:
    """Save weights and return a SamplingClient accepting bool | dict | StabilityInfo."""
    parse_stability_request(record_stability_info)
    raw = training._client if isinstance(training, TrainingClient) else training
    client = _unwrap_client(
        raw.save_weights_and_get_sampling_client(
            name=name,
            retry_config=retry_config,
        )
    )
    return StabilitySamplingClient(client, record_stability_info=record_stability_info)


async def save_weights_and_get_sampling_client_async(
    training: TinkerTrainingClient | TrainingClient,
    *,
    name: str | None = None,
    retry_config: RetryConfig | None = None,
    record_stability_info: StabilityRequest = False,
) -> StabilitySamplingClient:
    """Async variant of save_weights_and_get_sampling_client."""
    parse_stability_request(record_stability_info)
    raw = training._client if isinstance(training, TrainingClient) else training
    client = await _unwrap_client_async(
        await raw.save_weights_and_get_sampling_client_async(
            name=name,
            retry_config=retry_config,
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
    "save_weights_and_get_sampling_client",
    "save_weights_and_get_sampling_client_async",
]
