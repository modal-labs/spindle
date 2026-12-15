import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from fastapi import FastAPI

from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.providers.local import (
    InMemoryCaptures,
    InMemoryKeyValueStore,
    LocalEnginePlatform,
)
from tests.control_plane.test_http import (
    BASE_MODEL,
    DEFINITION,
    DEFINITIONS,
    created_model,
)
from tests.support import EchoExecutor

API_KEY = "tml-test"


Reply = Callable[[dict], AsyncIterator[Any]]


def openai_app(
    reply: Reply, captures: InMemoryCaptures | None = None
) -> tuple[FastAPI, list[dict]]:
    tasks = []

    async def sample(task: dict) -> AsyncIterator[Any]:
        tasks.append(task)
        async for chunk in reply(task):
            yield chunk

    plane = ControlPlane(
        InMemoryKeyValueStore(), LocalEnginePlatform(DEFINITION, EchoExecutor)
    )
    app = create_control_plane_app(
        plane,
        DEFINITIONS,
        api_key=API_KEY,
        retrieve_window=1.0,
        openai_sample=sample,
        openai_captures=captures,
    )
    return app, tasks


def openai_client(app: FastAPI, api_key: str = API_KEY) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="http://control-plane/oai/api/v1",
        headers={"Authorization": f"Bearer {api_key}"},
        transport=httpx.ASGITransport(app=app),
    )


async def exported_checkpoint(app: FastAPI) -> str:
    client = httpx.AsyncClient(
        base_url="http://control-plane",
        headers={"X-API-Key": API_KEY},
        transport=httpx.ASGITransport(app=app),
    )
    _, model_id = await created_model(client)
    saved = await client.post(
        "/api/v1/save_weights_for_sampler",
        json={"model_id": model_id, "seq_id": 1, "path": "step-1"},
    )
    exported = await client.post(
        "/api/v1/retrieve_future", json={"request_id": saved.json()["request_id"]}
    )
    await client.aclose()
    return exported.json()["path"]


async def completion(task: dict) -> AsyncIterator[Any]:
    yield {"status": 200, "content_type": "application/json"}
    yield json.dumps(
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": task["payload"]["body"]["model"],
            "choices": [
                {
                    "index": 0,
                    "text": " Paris",
                    "finish_reason": "stop",
                    "logprobs": None,
                    "token_ids": [9],
                    "prompt_token_ids": [1, 2],
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }
    ).encode()


def test_checkpoint_model_resolves_to_its_trained_weights() -> None:
    async def run() -> None:
        app, tasks = openai_app(completion)
        path = await exported_checkpoint(app)
        client = openai_client(app)
        for model in (path, f"{BASE_MODEL};{path}"):
            response = await client.post(
                "/completions",
                json={
                    "model": model,
                    "prompt": [1, 2],
                    "stop": [7],
                    "return_token_ids": True,
                    "lora_path": "other/adapter",
                },
            )
            assert response.json()["choices"][0]["token_ids"] == [9]
        assert [task["payload"]["body"]["model"] for task in tasks] == [
            path,
            f"{BASE_MODEL};{path}",
        ]
        task = tasks[0]
        assert task["publish_version"] == 1
        assert task["payload"] == {
            "route": "completions",
            "body": {
                "model": path,
                "prompt": [1, 2],
                "stop_token_ids": [7],
                "return_token_ids": True,
            },
        }

        await client.post("/completions", json={"model": BASE_MODEL, "prompt": "Hi"})
        assert tasks[-1]["model_id"] is None

    asyncio.run(run())


def test_streamed_chat_relays_events_and_errors_use_openai_shape() -> None:
    async def chat(task: dict) -> AsyncIterator[Any]:
        yield {"status": 200, "content_type": "text/event-stream"}
        chunk = {
            "id": "chat-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": BASE_MODEL,
            "choices": [{"index": 0, "delta": {"content": "391"}}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def run() -> None:
        app, _ = openai_app(chat)
        client = openai_client(app)
        messages = [{"role": "user", "content": "What is 17 * 23?"}]
        streamed = await client.post(
            "/chat/completions",
            json={"model": BASE_MODEL, "messages": messages, "stream": True},
        )
        assert streamed.headers["content-type"].startswith("text/event-stream")
        events = [line for line in streamed.text.splitlines() if line]
        assert json.loads(events[0][6:])["choices"][0]["delta"] == {"content": "391"}
        assert events[-1] == "data: [DONE]"

        unknown = await client.post(
            "/chat/completions", json={"model": "unknown/model", "messages": messages}
        )
        assert unknown.status_code == 400
        assert "unsupported base_model" in unknown.json()["error"]["message"]

        rejected = await openai_client(app, "wrong").post(
            "/chat/completions", json={"model": BASE_MODEL, "messages": messages}
        )
        assert rejected.status_code == 401
        assert rejected.json()["error"]["type"] == "unauthorized"

    asyncio.run(run())


async def chat_reply(task: dict) -> AsyncIterator[Any]:
    yield {"status": 200, "content_type": "application/json"}
    yield json.dumps(
        {
            "id": "chat-1",
            "object": "chat.completion",
            "created": 1,
            "model": BASE_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "391"},
                    "finish_reason": "stop",
                    "logprobs": {
                        "content": [
                            {"token": "39", "logprob": -0.5, "top_logprobs": []},
                            {"token": "1", "logprob": -0.25, "top_logprobs": []},
                        ]
                    },
                    "prompt_token_ids": [1, 2, 3],
                    "response_token_ids": [8, 9],
                }
            ],
        }
    ).encode()


CAPTURE = "rollout-0123456789abcdef"


@pytest.mark.parametrize(
    ("asked", "kept"),
    [
        ((), ()),
        (("logprobs",), ("logprobs",)),
        (("return_token_ids",), ("prompt_token_ids", "response_token_ids")),
        (("return_prompt_token_ids",), ("prompt_token_ids",)),
    ],
)
def test_capture_records_turns_and_returns_only_requested_fields(
    asked: tuple[str, ...], kept: tuple[str, ...]
) -> None:
    async def run() -> None:
        app, tasks = openai_app(chat_reply, InMemoryCaptures())
        client = openai_client(app)
        messages = [{"role": "user", "content": "What is 17 * 23?"}]
        response = await client.post(
            "/chat/completions",
            json={
                "model": BASE_MODEL,
                "messages": messages,
                **dict.fromkeys(asked, True),
            },
            headers={"X-Spindle-Capture": CAPTURE},
        )
        choice = response.json()["choices"][0]
        assert (choice["logprobs"] is not None) == ("logprobs" in kept)
        for field in ("prompt_token_ids", "response_token_ids"):
            assert (field in choice) == (field in kept)
        body = tasks[-1]["payload"]["body"]
        assert body["logprobs"] and body["return_token_ids"]
        assert body["return_prompt_token_ids"]

        (turn,) = (await client.get(f"/captures/{CAPTURE}")).json()["turns"]
        assert turn["messages"] == messages
        assert turn["message"]["content"] == "391"
        assert turn["prompt_token_ids"] == [1, 2, 3]
        assert turn["response_token_ids"] == [8, 9]
        assert turn["logprobs"] == [-0.5, -0.25]

        assert (await client.delete(f"/captures/{CAPTURE}")).status_code == 204
        assert (await client.get(f"/captures/{CAPTURE}")).json()["turns"] == []

    asyncio.run(run())


def test_capture_rejects_streams_completions_and_short_ids() -> None:
    async def run() -> None:
        app, tasks = openai_app(chat_reply, InMemoryCaptures())
        client = openai_client(app)
        messages = [{"role": "user", "content": "Hi"}]
        for route, body, capture in (
            ("/chat/completions", {"messages": messages, "stream": True}, CAPTURE),
            ("/completions", {"prompt": "Hi"}, CAPTURE),
            ("/chat/completions", {"messages": messages}, "rollout-1"),
        ):
            response = await client.post(
                route,
                json={"model": BASE_MODEL, **body},
                headers={"X-Spindle-Capture": capture},
            )
            assert response.status_code == 400
        assert tasks == []

    asyncio.run(run())
