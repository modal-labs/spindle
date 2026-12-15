import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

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


def test_capture_records_turns_and_hides_fields_the_caller_did_not_ask_for() -> None:
    async def run() -> None:
        captures = InMemoryCaptures()
        app, tasks = openai_app(chat_reply, captures)
        client = openai_client(app)
        messages = [{"role": "user", "content": "What is 17 * 23?"}]
        headers = {"X-Spindle-Capture": "rollout-1"}

        plain = await client.post(
            "/chat/completions",
            json={"model": BASE_MODEL, "messages": messages},
            headers=headers,
        )
        choice = plain.json()["choices"][0]
        assert choice["logprobs"] is None
        assert "prompt_token_ids" not in choice
        assert "response_token_ids" not in choice
        body = tasks[-1]["payload"]["body"]
        assert body["logprobs"] and body["return_token_ids"]
        assert body["return_prompt_token_ids"]

        asked = await client.post(
            "/chat/completions",
            json={"model": BASE_MODEL, "messages": messages, "logprobs": True},
            headers=headers,
        )
        assert asked.json()["choices"][0]["logprobs"]["content"][0]["logprob"] == -0.5

        read = await client.get("/captures/rollout-1")
        turns = read.json()["turns"]
        assert len(turns) == 2
        assert turns[0]["messages"] == messages
        assert turns[0]["message"]["content"] == "391"
        assert turns[0]["prompt_token_ids"] == [1, 2, 3]
        assert turns[0]["response_token_ids"] == [8, 9]
        assert turns[0]["logprobs"] == [-0.5, -0.25]

        assert (await client.delete("/captures/rollout-1")).status_code == 204
        assert (await client.get("/captures/rollout-1")).json()["turns"] == []

    asyncio.run(run())


def test_capture_rejects_streams_completions_and_bad_ids() -> None:
    async def run() -> None:
        app, tasks = openai_app(chat_reply, InMemoryCaptures())
        client = openai_client(app)
        messages = [{"role": "user", "content": "Hi"}]
        for route, body, capture in (
            ("/chat/completions", {"messages": messages, "stream": True}, "a"),
            ("/completions", {"prompt": "Hi"}, "a"),
            ("/chat/completions", {"messages": messages}, "../a"),
        ):
            response = await client.post(
                route,
                json={"model": BASE_MODEL, **body},
                headers={"X-Spindle-Capture": capture},
            )
            assert response.status_code == 400
        assert (await client.get("/captures/..")).status_code in {400, 404}
        assert tasks == []

        uncaptured, _ = openai_app(chat_reply)
        missing = await openai_client(uncaptured).post(
            "/chat/completions",
            json={"model": BASE_MODEL, "messages": messages},
            headers={"X-Spindle-Capture": "a"},
        )
        assert missing.status_code == 404

    asyncio.run(run())
