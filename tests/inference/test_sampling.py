import asyncio
import base64
import json
import socket
import weakref
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from spindle.errors import RequestRejected
from spindle.inference import sampling
from spindle.inference.sampling import sample_task
from spindle.inference.version_headers import ADAPTER_MISSING_HEADER
from spindle.stability import InMemoryCaptureStore


def response(
    version: int,
    token: int = 5,
    *,
    end_version: int | None = None,
    cached_tokens: int = 0,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "meta_info": {
                "finish_reason": "stop",
                "output_token_logprobs": [[-0.1, token]],
                "weight_version_start": version,
                "weight_version_end": (version if end_version is None else end_version),
                "cached_tokens": cached_tokens,
            }
        },
    )


def task(*, latest: bool = False) -> dict:
    return {
        "request_id": "request-a",
        "sampling_session_id": "sample-a",
        "model_id": "model-a",
        "publish_version": 7,
        "latest": latest,
        "payload": {
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]},
            "sampling_params": {"max_tokens": 1, "seed": 10},
        },
    }


def test_weight_version_headers_satisfy_validation_and_stats() -> None:
    stats: dict = {}
    seen_headers: dict[str, str] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen_headers.update(request.headers)
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "finish_reason": "stop",
                    "output_token_logprobs": [[-0.1, 5]],
                }
            },
            headers={
                "x-spindle-weight-version-start": "7",
                "x-spindle-weight-version-end": "7",
            },
        )

    result = asyncio.run(
        sample_task(
            task(),
            "http://rollout",
            transport=httpx.MockTransport(handle),
            stats=stats,
            retry_timeout=0,
        )
    )

    assert seen_headers["x-spindle-accept-version-headers"] == "1"
    assert result["sequences"][0]["tokens"] == [5]
    assert stats["version_served_start"] == 7
    assert stats["version_served_end"] == 7


def test_exact_sampling_pins_version() -> None:
    body = {}
    events = []

    def handle(request: httpx.Request) -> httpx.Response:
        body.update(json.loads(request.content))
        result = response(7).json()
        result["meta_info"]["dp_rank"] = 2
        return httpx.Response(200, json=result)

    result = asyncio.run(
        sample_task(
            task(),
            "http://rollout",
            transport=httpx.MockTransport(handle),
            on_event=events.append,
        )
    )

    assert "routed_dp_rank" not in body
    assert "routing_key" not in body
    assert "routed_dp_rank" not in events[0]["attrs"]
    assert events[-1]["attrs"]["routed_dp_rank"] == 2
    assert body["weight_run_id"] == "model-a"
    assert body["weight_version"] == {"min_version": None, "exact_version": 7}
    assert result["sequences"][0]["tokens"] == [5]


@pytest.mark.parametrize("first", [None, [None, 1], {"logprob": None, "token_id": 1}])
def test_prompt_logprobs_preserve_undefined_first_token(first) -> None:
    request = task()
    request["payload"]["prompt_logprobs"] = True
    request["payload"]["prompt"]["chunks"][0]["tokens"] = [1, 2]
    body = response(7).json()
    body["meta_info"]["input_token_logprobs"] = [first, [-0.25, 2]]
    result = asyncio.run(
        sample_task(
            request,
            "http://rollout",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)),
        )
    )
    assert result["prompt_logprobs"] == [None, -0.25]


def test_grouped_sampling_shares_affinity() -> None:
    request = task()
    request["payload"]["num_samples"] = 4
    sessions = []
    bodies = []

    def handle(http_request: httpx.Request) -> httpx.Response:
        sessions.append(http_request.headers["Modal-Session-ID"])
        bodies.append(json.loads(http_request.content))
        return response(7)

    result = asyncio.run(
        sample_task(
            request,
            "http://rollout",
            transport=httpx.MockTransport(handle),
        )
    )

    assert len(result["sequences"]) == 4
    assert sessions == ["request-a"] * 4
    assert {body["routing_key"] for body in bodies} == set(sessions)
    assert all("session_id" not in body for body in bodies)
    assert all("routed_dp_rank" not in b for b in bodies)
    assert {body["sampling_params"]["sampling_seed"] for body in bodies} == {
        10,
        11,
        12,
        13,
    }


def test_sample_stats_count_prompt_tokens_once_per_sample() -> None:
    request = task()
    request["payload"]["num_samples"] = 4
    request["payload"]["prompt"]["chunks"][0]["tokens"] = [1, 2, 3]
    cached = iter([0, 2, 2, 2])  # The first sample warms the prefix cache.
    stats: dict = {}

    asyncio.run(
        sample_task(
            request,
            "http://rollout",
            transport=httpx.MockTransport(
                lambda _: response(7, cached_tokens=next(cached))
            ),
            stats=stats,
        )
    )

    assert (
        stats["prefill_tokens"],
        stats["cached_prompt_tokens"],
        stats["generated_tokens"],
    ) == (12, 6, 4)


def test_multiturn_affinity_tracks_prefix_cache_hit_rate() -> None:
    cached_sequences: dict[tuple[str, str], list[int]] = {}
    sessions = []
    bodies = []

    def handle(http_request: httpx.Request) -> httpx.Response:
        session_id = http_request.headers["Modal-Session-ID"]
        body = json.loads(http_request.content)
        route = (session_id, body["routing_key"])
        prompt = body["input_ids"]
        previous = cached_sequences.get(route, [])
        cached_tokens = 0
        for actual, expected in zip(prompt, previous, strict=False):
            if actual != expected:
                break
            cached_tokens += 1
        output_token = 100 + len(bodies)
        cached_sequences[route] = [*prompt, output_token]
        sessions.append(session_id)
        bodies.append(body)
        return response(7, token=output_token, cached_tokens=cached_tokens)

    prompt = [11, 12, 13, 14]
    prompt_lengths = []
    cache_hits = []
    expected_reusable = []
    for turn in range(4):
        request = task()
        request["request_id"] = f"sample-a:{turn}"
        request["payload"]["cache_affinity_key"] = "trajectory-a"
        request["payload"]["prompt"]["chunks"][0]["tokens"] = list(prompt)
        result = asyncio.run(
            sample_task(
                request,
                "http://rollout",
                transport=httpx.MockTransport(handle),
            )
        )
        prompt_lengths.append(len(prompt))
        cache_hits.append(result["prompt_cache_hit_tokens"])
        if turn:
            expected_reusable.append(len(prompt) - 1)
        prompt.extend(result["sequences"][0]["tokens"])
        prompt.append(20 + turn)

    assert len(set(sessions)) == 1
    assert len({body["routing_key"] for body in bodies}) == 1
    assert {body["session_id"] for body in bodies} == set(sessions)
    assert cache_hits == [0, *expected_reusable]
    eligible_prefix_hit_rate = sum(cache_hits[1:]) / sum(expected_reusable)
    assert eligible_prefix_hit_rate == 1.0
    assert sum(cache_hits) / sum(prompt_lengths) > 0.7


# A chat-shaped transcript: messages end with END, assistant turns open with HEADER.
END, START, ASSISTANT, TOOL = 200007, 200006, 173781, 99
HEADER = [END, START, ASSISTANT]


def conversation(question: list[int], replies: list[list[int]]) -> list[list[int]]:
    """Prompts of each turn: system + question, then reply and tool result per turn."""
    prompt = [7] * 20 + question + HEADER
    prompts = [list(prompt)]
    for reply in replies:
        prompt += [*reply, END, START, TOOL, 42, *HEADER]
        prompts.append(list(prompt))
    return prompts


def route_sessions(prompts: list[list[int]], sampling_session_id: str = "sample-a"):
    sessions = []

    def handle(request: httpx.Request) -> httpx.Response:
        sessions.append(request.headers["Modal-Session-ID"])
        return response(7)

    for turn, prompt in enumerate(prompts):
        request = task()
        request["request_id"] = f"turn-{turn}"
        request["sampling_session_id"] = sampling_session_id
        request["payload"]["prompt"]["chunks"][0]["tokens"] = prompt
        asyncio.run(
            sample_task(
                request, "http://rollout", transport=httpx.MockTransport(handle)
            )
        )
    return sessions


def test_conversation_turns_share_a_route_without_affinity_key() -> None:
    first = route_sessions(conversation([1, 2], [[30, 31], [32], [33, 34]]))
    # The same question with a different first reply is a different conversation.
    second = route_sessions(conversation([1, 2], [[40], [32], [33, 34]]))

    assert first[0] == second[0] == "turn-0"
    assert len(set(first[1:])) == 1 and first[1].startswith("conversation-")
    assert len(set(second[1:])) == 1 and second[1] != first[1]


def test_single_turn_prompts_keep_request_routing() -> None:
    prompts = [[7] * 20 + [n] + HEADER for n in range(3)] + [[1, 2, 3]]
    assert route_sessions(prompts) == ["turn-0", "turn-1", "turn-2", "turn-3"]


def test_explicit_affinity_key_overrides_conversation_route() -> None:
    prompt = conversation([1, 2], [[30]])[1]
    sessions = []

    def handle(request: httpx.Request) -> httpx.Response:
        sessions.append(request.headers["Modal-Session-ID"])
        return response(7)

    request = task()
    request["payload"]["cache_affinity_key"] = "trajectory-a"
    request["payload"]["prompt"]["chunks"][0]["tokens"] = prompt
    asyncio.run(
        sample_task(request, "http://rollout", transport=httpx.MockTransport(handle))
    )
    assert sessions[0].startswith("affinity-")


def test_affinity_route_is_namespaced_by_sampling_session_and_key() -> None:
    sessions = []

    def handle(request: httpx.Request) -> httpx.Response:
        sessions.append(request.headers["Modal-Session-ID"])
        return response(7)

    for sampling_session_id, affinity_key in (
        ("sample-a", "trajectory-a"),
        ("sample-b", "trajectory-a"),
        ("sample-a", "trajectory-b"),
    ):
        request = task()
        request["sampling_session_id"] = sampling_session_id
        request["payload"]["cache_affinity_key"] = affinity_key
        asyncio.run(
            sample_task(
                request,
                "http://rollout",
                transport=httpx.MockTransport(handle),
            )
        )

    assert len(set(sessions)) == 3
    assert all(session.startswith("affinity-") for session in sessions)


@pytest.mark.parametrize("key", ["", "   ", 42, "x" * 257])
def test_invalid_cache_affinity_key_is_rejected(key) -> None:
    request = task()
    request["payload"]["cache_affinity_key"] = key
    with pytest.raises(ValueError, match="cache_affinity_key"):
        asyncio.run(sample_task(request, "http://rollout"))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("topk_sample_logprobs", 5),
        ("target_prompt_logprobs", {"data": [1], "dtype": "int64"}),
        ("prompt_alt_tokens_k", 2),
    ],
)
def test_unsupported_sdk_sampling_options_are_rejected(key, value) -> None:
    request = task()
    request["payload"][key] = value
    with pytest.raises(ValueError, match=f"{key} is not supported"):
        asyncio.run(sample_task(request, "http://rollout"))


def test_prompt_logprobs_last_n_scores_only_the_suffix() -> None:
    request = task()
    request["payload"].update(
        prompt_logprobs=True, topk_prompt_logprobs=1, prompt_logprobs_last_n=2
    )
    request["payload"]["prompt"]["chunks"][0]["tokens"] = [1, 2, 3, 4, 5]
    body = response(7).json()
    body["meta_info"]["input_token_logprobs"] = [[None, 3], [-0.4, 4], [-0.5, 5]]
    body["meta_info"]["input_top_logprobs"] = [None, [[-0.4, 4]], [[-0.5, 5]]]
    sent = {}

    def handle(http_request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(http_request.content))
        return httpx.Response(200, json=body)

    result = asyncio.run(
        sample_task(request, "http://rollout", transport=httpx.MockTransport(handle))
    )

    assert sent["logprob_start_len"] == 2
    assert result["prompt_logprobs"] == [None, None, None, -0.4, -0.5]
    assert result["topk_prompt_logprobs"] == [
        None,
        None,
        None,
        [(4, -0.4)],
        [(5, -0.5)],
    ]


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"prompt_logprobs_last_n": 1}, "requires prompt_logprobs"),
        ({"prompt_logprobs": True, "prompt_logprobs_last_n": 0}, "between 1"),
        ({"prompt_logprobs": True, "prompt_logprobs_last_n": 1}, "between 1"),
        (
            {
                "prompt_logprobs": True,
                "prompt_logprobs_last_n": 1,
                "prompt": {"chunks": [{"type": "image", "data": "x"}]},
            },
            "need expected_tokens",
        ),
        (
            {
                "prompt_logprobs": True,
                "prompt_logprobs_last_n": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": "12"}]},
            },
            "must be integers",
        ),
        (
            {"prompt_logprobs": True, "prompt_logprobs_last_n": 1, "prompt": [1, 2]},
            "object with chunks",
        ),
    ],
)
def test_invalid_prompt_logprobs_last_n_is_rejected(update, message) -> None:
    request = task()
    request["payload"].update(update)
    with pytest.raises(ValueError, match=message):
        asyncio.run(sample_task(request, "http://rollout"))


def test_inert_sdk_sampling_option_defaults_are_accepted() -> None:
    request = task()
    request["payload"].update(
        topk_sample_logprobs=0,
        target_prompt_logprobs=None,
        prompt_alt_tokens_k=0,
        prompt_logprobs_last_n=None,
    )
    asyncio.run(
        sample_task(
            request,
            "http://rollout",
            transport=httpx.MockTransport(lambda _: response(7)),
        )
    )


def test_missing_max_tokens_defaults_to_remaining_context() -> None:
    request = task()
    request["payload"]["prompt"]["chunks"][0]["tokens"] = [1, 2, 3]
    request["payload"]["sampling_params"] = {"temperature": 0.7}
    body = {}

    def handle(http_request: httpx.Request) -> httpx.Response:
        body.update(json.loads(http_request.content))
        return response(7)

    asyncio.run(
        sample_task(
            request,
            "http://rollout",
            context_length=10,
            transport=httpx.MockTransport(handle),
        )
    )

    assert body["sampling_params"]["max_new_tokens"] == 6


def test_explicit_max_tokens_wins_over_context_default() -> None:
    body = {}

    def handle(http_request: httpx.Request) -> httpx.Response:
        body.update(json.loads(http_request.content))
        return response(7)

    asyncio.run(
        sample_task(
            task(),
            "http://rollout",
            context_length=10,
            transport=httpx.MockTransport(handle),
        )
    )

    assert body["sampling_params"]["max_new_tokens"] == 1


def test_prompt_filling_context_is_rejected() -> None:
    request = task()
    request["payload"]["prompt"]["chunks"][0]["tokens"] = [1, 2, 3]
    request["payload"]["sampling_params"] = {}

    with pytest.raises(ValueError, match="no room"):
        asyncio.run(
            sample_task(
                request,
                "http://rollout",
                context_length=3,
                transport=httpx.MockTransport(lambda _: response(7)),
            )
        )


IMAGE_TOKEN = 9


def image_task(*chunks: dict) -> dict:
    request = task()
    request["payload"]["prompt"]["chunks"] = list(chunks)
    request["payload"]["sampling_params"] = {}
    return request


def image_chunk(expected_tokens: int | None = 4) -> dict:
    return {
        "type": "image",
        "data": "aW1n",
        "format": "png",
        "expected_tokens": expected_tokens,
    }


def text_chunk(*tokens: int) -> dict:
    return {"type": "encoded_text", "tokens": list(tokens)}


def image_response(prompt_tokens: int) -> httpx.Response:
    reply = response(7)
    meta = json.loads(reply.content)["meta_info"]
    return httpx.Response(
        200, json={"meta_info": {**meta, "prompt_tokens": prompt_tokens}}
    )


def test_image_chunks_reach_the_sampler_as_placeholders_with_their_images() -> None:
    body = {}
    stats: dict = {}

    def handle(http_request: httpx.Request) -> httpx.Response:
        body.update(json.loads(http_request.content))
        return image_response(7)

    asyncio.run(
        sample_task(
            image_task(text_chunk(1, 2), image_chunk(), text_chunk(3)),
            "http://rollout",
            context_length=16,
            image_token_id=IMAGE_TOKEN,
            transport=httpx.MockTransport(handle),
            stats=stats,
        )
    )

    assert body["input_ids"] == [1, 2, IMAGE_TOKEN, 3]
    assert body["image_data"] == ["data:image/png;base64,aW1n"]
    assert body["sampling_params"]["max_new_tokens"] == 16 - 7 - 1
    assert stats["prompt_tokens"] == 7


UNDECODABLE = httpx.Response(
    400,
    json={
        "error": {
            "message": "Error while loading data data:image/png;base64,aW1n...: "
            "Could not decode image"
        }
    },
)


@pytest.mark.parametrize(
    ("chunks", "image_token_id", "reply", "message"),
    [
        ([image_chunk()], None, image_response(4), "does not accept image inputs"),
        ([image_chunk(None)], IMAGE_TOKEN, image_response(4), "need expected_tokens"),
        (
            [text_chunk(1, IMAGE_TOKEN), image_chunk()],
            IMAGE_TOKEN,
            image_response(6),
            "reserved",
        ),
        (
            [text_chunk(1), image_chunk(5)],
            IMAGE_TOKEN,
            image_response(5),
            "encodes it as 5",
        ),
        (
            [image_chunk()],
            IMAGE_TOKEN,
            UNDECODABLE,
            "^Error while loading data <image>: Could not decode image$",
        ),
        (
            [text_chunk(1, 2)],
            None,
            httpx.Response(400, json={"error": {"message": "The input is too long"}}),
            "^The input is too long$",
        ),
        (
            [text_chunk(1, 2)],
            None,
            httpx.Response(400, json={"error": "temperature must be a number"}),
            "^temperature must be a number$",
        ),
        (
            [text_chunk(1, 2)],
            None,
            httpx.Response(400, json={"object": "error", "message": "bad top_p"}),
            "^bad top_p$",
        ),
    ],
)
def test_prompts_the_sampler_cannot_serve_are_rejected(
    chunks: list[dict],
    image_token_id: int | None,
    reply: httpx.Response,
    message: str,
) -> None:
    with pytest.raises(RequestRejected, match=message):
        asyncio.run(
            sample_task(
                image_task(*chunks),
                "http://rollout",
                context_length=16,
                image_token_id=image_token_id,
                transport=httpx.MockTransport(lambda _: reply),
            )
        )


def test_a_broken_sampler_reply_is_not_blamed_on_the_request() -> None:
    reply = httpx.Response(200, json=["not", "an", "object"])
    with pytest.raises(ValueError) as raised:
        asyncio.run(
            sample_task(
                image_task(text_chunk(1, 2)),
                "http://rollout",
                transport=httpx.MockTransport(lambda _: reply),
            )
        )
    assert not isinstance(raised.value, RequestRejected)


def test_latest_sampling_sets_version_floor() -> None:
    body = {}

    def handle(request: httpx.Request) -> httpx.Response:
        body.update(json.loads(request.content))
        return response(8)

    asyncio.run(
        sample_task(
            task(latest=True),
            "http://rollout",
            transport=httpx.MockTransport(handle),
        )
    )

    assert body["weight_version"] == {"min_version": 7, "exact_version": None}


def test_latest_sampling_accepts_in_place_version_advance() -> None:
    result = asyncio.run(
        sample_task(
            task(latest=True),
            "http://rollout",
            transport=httpx.MockTransport(lambda _: response(7, end_version=8)),
        )
    )

    assert result["sequences"][0]["tokens"] == [5]


def test_exact_sampling_retries_in_place_version_advance() -> None:
    responses = iter((response(7, end_version=8), response(7)))
    sleep = AsyncMock()
    with patch("spindle.inference.sampling.asyncio.sleep", sleep):
        result = asyncio.run(
            sample_task(
                task(),
                "http://rollout",
                transport=httpx.MockTransport(lambda _: next(responses)),
            )
        )

    sleep.assert_awaited_once()
    assert result["sequences"][0]["tokens"] == [5]


def test_sampling_backs_off_version_conflicts() -> None:
    statuses = iter((409, 200))

    def handle(_: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return response(7) if status == 200 else httpx.Response(status)

    sleep = AsyncMock()
    with (
        patch("spindle.inference.sampling.asyncio.sleep", sleep),
        patch("spindle.inference.sampling.random.uniform", return_value=1),
    ):
        result = asyncio.run(
            sample_task(
                task(),
                "http://rollout",
                transport=httpx.MockTransport(handle),
            )
        )

    sleep.assert_awaited_once_with(1.0)
    assert result["sequences"][0]["tokens"] == [5]


def missing_adapter() -> httpx.Response:
    return httpx.Response(409, headers={ADAPTER_MISSING_HEADER: "1"})


@pytest.mark.parametrize("latest", [False, True])
def test_sampling_stages_a_missing_adapter_before_backing_off(latest: bool) -> None:
    replies = iter((missing_adapter(), missing_adapter(), response(7)))
    staged = []

    async def stage(identity: str) -> None:
        staged.append((identity, sleep.await_count))

    sleep = AsyncMock()
    with patch("spindle.inference.sampling.asyncio.sleep", sleep):
        result = asyncio.run(
            sample_task(
                task(latest=latest),
                "http://rollout",
                transport=httpx.MockTransport(lambda _: next(replies)),
                on_missing_adapter=stage,
            )
        )

    # The second reply may come from a replica that is still starting.
    assert staged == [("model-a/weight_v000007", 0)] * 2
    sleep.assert_awaited_once()
    assert result["sequences"][0]["tokens"] == [5]


def test_sampling_reroutes_immediate_overload_response() -> None:
    sessions = []

    def handle(request: httpx.Request) -> httpx.Response:
        sessions.append(request.headers["Modal-Session-ID"])
        assert request.url.path == "/generate"
        if len(sessions) == 1:
            return httpx.Response(503, text="queue full")
        return response(7)

    with (
        patch(
            "spindle.inference.sampling.asyncio.sleep",
            AsyncMock(),
        ),
        patch("spindle.inference.sampling.random.uniform", return_value=1),
    ):
        result = asyncio.run(
            sample_task(
                task(),
                "http://rollout",
                transport=httpx.MockTransport(handle),
            )
        )

    assert sessions == ["request-a", "request-a:retry-1"]
    assert result["sequences"][0]["tokens"] == [5]


def test_sampling_sends_extra_headers() -> None:
    seen = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return response(7)

    asyncio.run(
        sample_task(
            task(),
            "http://rollout",
            transport=httpx.MockTransport(handle),
            api_key="key",
            headers={"Modal-Key": "wk-a", "Modal-Secret": "ws-a"},
        )
    )

    assert seen["modal-key"] == "wk-a"
    assert seen["modal-secret"] == "ws-a"
    assert seen["x-api-key"] == "key"


def test_sampling_reports_saturation_and_touches_while_waiting() -> None:
    on_wait = AsyncMock()
    with (
        patch("spindle.inference.sampling.asyncio.sleep", AsyncMock()),
        pytest.raises(RuntimeError, match=r"rollout saturated after 0s: HTTP 503"),
    ):
        asyncio.run(
            sample_task(
                task(),
                "http://rollout",
                retry_timeout=0,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(503, text="queue full")
                ),
                on_wait=on_wait,
            )
        )

    on_wait.assert_not_awaited()
    responses = iter((httpx.Response(503, text="queue full"), response(7)))
    with patch("spindle.inference.sampling.asyncio.sleep", AsyncMock()):
        asyncio.run(
            sample_task(
                task(),
                "http://rollout",
                transport=httpx.MockTransport(lambda _: next(responses)),
                on_wait=on_wait,
            )
        )

    on_wait.assert_awaited_once()


def test_exact_sampling_rejects_wrong_response_version() -> None:
    hosts = []

    async def gateways() -> tuple[str, ...]:
        return ("http://replica-a", "http://replica-b")

    def handle(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return response(6 if request.url.host == "replica-a" else 7)

    with patch(
        "spindle.inference.sampling.asyncio.sleep",
        AsyncMock(),
    ):
        result = asyncio.run(
            sample_task(
                task(),
                gateways,
                transport=httpx.MockTransport(handle),
            )
        )

    assert hosts == ["replica-a", "replica-b"]
    assert result["sequences"][0]["tokens"] == [5]


def test_default_transport_enables_tcp_keepalive() -> None:
    transport = sampling.keepalive_transport()
    assert transport._pool._socket_options == list(sampling.TCP_KEEPALIVE_OPTIONS)
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in sampling.TCP_KEEPALIVE_OPTIONS

    with patch.object(
        sampling,
        "keepalive_transport",
        return_value=httpx.MockTransport(lambda _: response(7)),
    ) as default_transport:
        asyncio.run(sample_task(task(), "http://rollout"))
    default_transport.assert_called_once_with()


def test_dynamic_route_wait_refreshes_demand_and_retries_deleted_gateway():
    async def check():
        lookups, requests, events = [], [], []

        async def resolve():
            lookups.append(True)  # The scoped resolver refreshes demand here.
            if len(lookups) == 1:
                return ()
            return ("http://old",) if len(lookups) == 2 else ("http://new",)

        def handle(request):
            requests.append(request)
            return httpx.Response(404) if request.url.host == "old" else response(7)

        request = task()
        request["payload"]["cache_affinity_key"] = "trajectory-a"
        with patch("spindle.inference.sampling.asyncio.sleep", AsyncMock()):
            result = await sample_task(
                request,
                resolve,
                headers={"Modal-Key": "proxy-id", "Modal-Secret": "proxy-secret"},
                on_event=events.append,
                transport=httpx.MockTransport(handle),
            )
        assert [r.url.host for r in requests] == ["old", "new"]
        assert len(lookups) == 3
        assert result["sequences"][0]["tokens"] == [5]
        assert all(r.headers["Modal-Key"] == "proxy-id" for r in requests)
        assert all(r.headers["Modal-Secret"] == "proxy-secret" for r in requests)
        bodies = [json.loads(r.content) for r in requests]
        assert len({b["session_id"] for b in bodies}) == 1
        assert len({b["routing_key"] for b in bodies}) == 1
        assert all(
            r.headers["Modal-Session-ID"] == b["session_id"]
            for r, b in zip(requests, bodies, strict=True)
        )
        attempts = [e["attrs"] for e in events if e["name"] == "sample_attempt"]
        assert [a["http_status"] for a in attempts] == [404, 200]
        assert [a["ok"] for a in attempts] == [False, True]

    asyncio.run(check())


def test_transport_error_on_nonfirst_sample_is_observable(capsys):
    request = task()
    request["payload"]["num_samples"] = 2
    attempts = {}

    def handle(http_request):
        seed = json.loads(http_request.content)["sampling_params"]["sampling_seed"]
        attempts[seed] = attempts.get(seed, 0) + 1
        if seed == 11 and attempts[seed] == 1:
            raise httpx.ReadError("connection reset", request=http_request)
        return response(7)

    with patch("spindle.inference.sampling.asyncio.sleep", new=AsyncMock()):
        result = asyncio.run(
            sample_task(
                request, "http://rollout", transport=httpx.MockTransport(handle)
            )
        )
    assert len(result["sequences"]) == 2
    logs = capsys.readouterr().out
    assert "sample=1 attempt=1 elapsed_seconds=" in logs
    assert "reason=ReadError: connection reset" in logs
    assert "sample=1 attempts=1 transport_retries=1" in logs


def test_aborted_generation_is_not_returned_as_successful_rollout():
    def handle(request):
        body = response(7).json()
        body["meta_info"]["finish_reason"] = {"type": "abort"}
        return httpx.Response(200, json=body)

    with pytest.raises(RuntimeError, match="aborted generation"):
        asyncio.run(
            sample_task(task(), "http://rollout", transport=httpx.MockTransport(handle))
        )


def test_empty_stop_list_disables_eos():
    seen = []
    request = task()
    request["payload"]["sampling_params"]["stop"] = []

    def handle(http_request):
        seen.append(json.loads(http_request.content)["sampling_params"])
        return response(7)

    asyncio.run(
        sample_task(request, "http://rollout", transport=httpx.MockTransport(handle))
    )
    assert seen[0]["ignore_eos"] is True
    assert "stop" not in seen[0]


def test_tokenizerless_sampler_rejects_stop_strings():
    request = task()
    request["payload"]["sampling_params"]["stop"] = ["</answer>"]

    def handle(http_request):
        raise AssertionError("stop strings must not reach a tokenizer-less engine")

    with pytest.raises(ValueError, match="token IDs"):
        asyncio.run(
            sample_task(
                request,
                "http://rollout",
                stop_token_ids_only=True,
                transport=httpx.MockTransport(handle),
            )
        )


def test_tokenizerless_sampler_accepts_stop_token_ids():
    seen = []
    request = task()
    request["payload"]["sampling_params"]["stop"] = [7, 9]

    def handle(http_request):
        seen.append(json.loads(http_request.content)["sampling_params"])
        return response(7)

    asyncio.run(
        sample_task(
            request,
            "http://rollout",
            stop_token_ids_only=True,
            transport=httpx.MockTransport(handle),
        )
    )
    assert seen[0]["stop_token_ids"] == [7, 9]


@pytest.mark.parametrize("latest", [False, True])
def test_versioned_sessions_route_by_their_session_version(latest) -> None:
    from spindle.inference.native_router import RoutedResponse

    class Router:
        def __init__(self):
            self.keys = []
            self.bodies = []

        async def dispatch(self, adapter, affinity, *, body, **_):
            self.keys.append(adapter)
            self.bodies.append(body)
            return RoutedResponse(response(7), "replica", dict(wait_s=0.0))

    router = Router()
    asyncio.run(sample_task(task(latest=latest), "http://rollout", router=router))

    assert router.keys == [sampling.VersionRef("model-a", 7).identity]
    expected = (
        {"min_version": 7, "exact_version": None}
        if latest
        else {"min_version": None, "exact_version": 7}
    )
    assert router.bodies[0]["weight_version"] == expected


def openai_run(route: str, body: dict, handle, **kwargs) -> tuple[list, dict]:
    stats = {}

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        chunks = [
            chunk
            async for chunk in sampling.openai_task(
                {
                    "model_id": "model-a",
                    "publish_version": 7,
                    "latest": False,
                    "payload": {"route": route, "body": body},
                },
                "http://rollout",
                client=client,
                stats=stats,
                **kwargs,
            )
        ]
        await client.aclose()
        return chunks

    with patch("spindle.inference.sampling.asyncio.sleep", AsyncMock()):
        return asyncio.run(run()), stats


def test_openai_request_pins_the_checkpoint_and_retries_until_it_loads() -> None:
    model = "tinker://run:train:0/sampler_weights/step-7"
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            assert json.loads(request.content) == {"prompt": "Hi"}
            return httpx.Response(200, json={"count": 3})
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(409, json={"error": "adapter version is not ready"})
        usage = {"prompt_tokens": 3, "completion_tokens": 1}
        return httpx.Response(200, json={"model": "default", "usage": usage})

    chunks, stats = openai_run(
        "completions", {"model": model, "prompt": "Hi"}, handle, context_length=16
    )

    assert chunks[0]["status"] == 200
    assert json.loads(chunks[1])["model"] == model
    assert stats["prefill_tokens"] == 3 and stats["generated_tokens"] == 1
    assert len(sent) == 2
    assert sent[1]["model"] == "default"
    assert sent[1]["max_tokens"] == 12
    assert sent[1]["weight_run_id"] == "model-a"
    assert sent[1]["weight_version"] == {"min_version": None, "exact_version": 7}


def test_openai_request_stages_a_missing_adapter() -> None:
    replies = iter((missing_adapter(), httpx.Response(200, json={"model": "default"})))
    stage = AsyncMock()
    body = {"model": "tinker://run", "prompt": [1], "max_tokens": 1}
    chunks, _ = openai_run(
        "completions", body, lambda _: next(replies), on_missing_adapter=stage
    )
    assert chunks[0]["status"] == 200
    stage.assert_awaited_once_with("model-a/weight_v000007")


INLINE_IMAGE = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,AAAA"},
}


@pytest.mark.parametrize(
    ("part", "accepts_images", "error"),
    [
        (INLINE_IMAGE, True, None),
        (INLINE_IMAGE, False, "does not accept image inputs"),
        (
            {"type": "image_url", "image_url": {"url": "file:///etc/hostname"}},
            True,
            "base64 data URLs",
        ),
        (
            {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}},
            True,
            "'video_url' are not supported",
        ),
        (
            {"type": "image", "image": "https://example.com/a.png"},
            True,
            "'image' are not supported",
        ),
    ],
)
def test_openai_chat_sends_the_engine_only_inline_images(
    part: dict, accepts_images: bool, error: str | None
) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"model": "default"})

    content = [{"type": "text", "text": "What is this?"}, part]
    messages = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "assistant", "content": content},
    ]
    body = {"model": "Qwen/Qwen3-8B", "messages": messages}

    def run() -> list:
        return openai_run(
            "chat/completions", body, handle, accepts_images=accepts_images
        )[0]

    if error is None:
        assert run()[0]["status"] == 200
        assert calls == ["/v1/chat/completions"]
    else:
        with pytest.raises(ValueError, match=error):
            run()
        assert calls == []


def test_openai_engine_errors_return_without_retrying() -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(500, json={"message": "template failed"})

    chunks, _ = openai_run(
        "chat/completions",
        {"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "Hi"}]},
        handle,
    )

    assert calls == ["/v1/chat/completions"]
    assert chunks[0]["status"] == 500


@pytest.mark.parametrize("prompt_k", [2, 40])
def test_loom_capture_preserves_prompt_top_logprobs(prompt_k: int) -> None:
    store = InMemoryCaptureStore()
    request = task()
    request["session_id"] = "s"
    request["payload"]["topk_prompt_logprobs"] = prompt_k
    request["capture_plan"] = {
        "sampling_mask": True,
        "sampling_probabilities": True,
        "sampling_probabilities_mode": "top_k",
        "use_output_top_logprobs": True,
    }

    def handle(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert "_spindle_capture" not in body
        assert "return_sampling_mask" not in body
        assert "sampling_logprobs_mode" not in body
        assert body["top_logprobs_num"] == max(32, prompt_k)
        row = [[-5.0, i] for i in range(body["top_logprobs_num"])]
        meta = response(7).json()["meta_info"]
        meta.update(
            input_top_logprobs=[row],
            output_top_logprobs=[row],
            output_token_logprobs=[[-5.0, 5]],
        )
        return httpx.Response(200, json={"meta_info": meta})

    result = asyncio.run(
        sample_task(
            request,
            "http://rollout",
            capture_store=store,
            transport=httpx.MockTransport(handle),
        )
    )
    assert result["topk_prompt_logprobs"] == [[(i, -5.0) for i in range(prompt_k)]]
    capture = asyncio.run(store.read_sequence("s", "request-a:0"))
    assert capture is not None and capture.sampling_mask_ids is not None
    assert capture.sampling_mask_ids.tolist() == list(range(32))
    assert capture.sampling_mask_partial and capture.temperature == 1.0


@pytest.mark.parametrize(
    ("failure", "error", "message"),
    [
        ("abort", RuntimeError, "aborted generation"),
        ("invalid", RequestRejected, "token-aligned"),
        ("wrong_version", RuntimeError, "expected exactly"),
    ],
)
def test_failed_group_does_not_publish_captures(
    failure: str, error: type[Exception], message: str
) -> None:
    store = InMemoryCaptureStore()
    request = task()
    request.update(session_id="s", capture_plan={"sampling_mask": True})
    request["payload"]["num_samples"] = 2

    def handle(req: httpx.Request) -> httpx.Response:
        second = json.loads(req.content)["sampling_params"]["sampling_seed"] == 11
        version = 6 if second and failure == "wrong_version" else 7
        meta = response(version).json()["meta_info"]
        meta.update(
            output_token_sampling_mask=[[5]], output_token_sampling_logprobs=[-0.1]
        )
        if second and failure == "abort":
            meta["finish_reason"] = {"type": "abort"}
        if second and failure == "invalid":
            del meta["output_token_sampling_mask"]
        return httpx.Response(200, json={"meta_info": meta})

    with pytest.raises(error, match=message):
        asyncio.run(
            sample_task(
                request,
                "http://rollout",
                capture_store=store,
                transport=httpx.MockTransport(handle),
                retry_timeout=0,
            )
        )
    for index in range(2):
        assert asyncio.run(store.read_sequence("s", f"request-a:{index}")) is None


def test_rollout_releases_large_routes_before_group_finishes() -> None:
    rows = 1024
    request = task()
    request.update(session_id="s", capture_plan={"routed_experts": True})
    request["payload"].update(num_samples=2)
    request["payload"]["prompt"]["chunks"][0]["tokens"] = [1] * rows
    store = InMemoryCaptureStore()

    class Routes(str):
        pass

    async def run() -> None:
        loop = asyncio.get_running_loop()
        released = asyncio.Event()

        class RouteResponse(httpx.Response):
            def json(self, **kwargs: object) -> dict:
                body = super().json(**kwargs)
                meta = body["meta_info"]
                routes = Routes(meta["routed_experts"])
                weakref.finalize(routes, loop.call_soon_threadsafe, released.set)
                meta["routed_experts"] = routes
                return body

        async def handle(req: httpx.Request) -> httpx.Response:
            if json.loads(req.content)["sampling_params"]["sampling_seed"] == 11:
                await asyncio.wait_for(released.wait(), timeout=5)
                assert await store.read_sequence("s", "request-a:0") is None
            body = response(7).json()
            raw = b"\x01\x00\x00\x00" * (rows * 64 * 8)
            body["meta_info"]["routed_experts"] = base64.b64encode(raw).decode()
            return RouteResponse(200, json=body)

        await sample_task(
            request,
            "http://rollout",
            transport=httpx.MockTransport(handle),
            capture_store=store,
            capture_num_layers=64,
            capture_experts_per_token=8,
        )
        for i in range(2):
            capture = await store.read_sequence("s", f"request-a:{i}")
            assert capture is not None and capture.routed_experts is not None
            assert capture.routed_experts.shape == (rows, 64, 8)
            assert capture.routed_experts.nbytes == rows * 64 * 8 * 2
            assert (capture.routed_experts == 1).all()

    asyncio.run(run())
