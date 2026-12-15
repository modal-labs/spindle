"""Request shaping for Tinker's OpenAI-compatible inference API."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

OPENAI_PREFIX = "/oai/api/v1"

_COMMON_FIELDS = (
    "model",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stop",
    "stream",
    "stream_options",
)
_FIELDS = {
    "chat/completions": (
        *_COMMON_FIELDS,
        "messages",
        "max_completion_tokens",
        "max_tokens",
        "reasoning_effort",
        "separate_reasoning",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "logprobs",
        "top_logprobs",
        "return_token_ids",
        "return_prompt_token_ids",
    ),
    "completions": (
        *_COMMON_FIELDS,
        "prompt",
        "max_tokens",
        "logprobs",
        "return_token_ids",
    ),
}


def parse_model(model: object) -> tuple[str | None, str | None]:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model is required")
    base_model, separator, path = model.partition(";")
    if separator:
        if not base_model or not path.startswith("tinker://"):
            raise ValueError("model must be <base model>;<tinker:// checkpoint path>")
        return base_model, path
    if model.startswith("tinker://"):
        return None, model
    return model, None


def openai_request(route: str, body: object) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    request = {key: body[key] for key in _FIELDS[route] if body.get(key) is not None}
    stop = request.get("stop")
    if (
        isinstance(stop, list)
        and stop
        and all(
            isinstance(token, int) and not isinstance(token, bool) for token in stop
        )
    ):
        request["stop_token_ids"] = request.pop("stop")
    effort = request.get("reasoning_effort")
    if isinstance(effort, bool):
        del request["reasoning_effort"]
        request["chat_template_kwargs"] = {"enable_thinking": effort}
    if route == "chat/completions":
        if not request.get("messages"):
            raise ValueError("messages is required")
        return request
    if body.get("prompt_chunks") is not None:
        raise ValueError("prompt_chunks is not supported")
    prompt = request.get("prompt")
    if prompt is None or prompt == "" or prompt == []:
        raise ValueError("prompt is required")
    if isinstance(prompt, list) and isinstance(prompt[0], list | str):
        if len(prompt) != 1:
            raise ValueError("send one prompt per request")
        request["prompt"] = prompt[0]
    return request


def openai_error_body(status_code: int, content: bytes) -> dict[str, Any]:
    try:
        body = json.loads(content)
    except ValueError:
        body = content.decode(errors="replace")
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body
    if isinstance(body, dict):
        message = body.get("message") or body.get("error") or json.dumps(body)
        kind = body.get("type") or "invalid_request"
    else:
        message, kind = body, "invalid_request"
    return {"error": {"message": str(message), "type": kind, "code": status_code}}


CAPTURE_HEADER = "x-spindle-capture"
_CAPTURE_ID = re.compile(r"[A-Za-z0-9._-]{16,128}")
_CAPTURE_FIELDS = ("logprobs", "return_token_ids", "return_prompt_token_ids")


class OpenAICaptures(Protocol):
    async def append(self, capture_id: str, turn: dict[str, Any]) -> None: ...

    async def read(self, capture_id: str) -> list[dict[str, Any]]: ...

    async def delete(self, capture_id: str) -> None: ...


def capture_id(value: str) -> str:
    if not _CAPTURE_ID.fullmatch(value):
        raise ValueError(
            "capture ID must be 16-128 letters, digits, '.', '_' or '-', "
            "such as a random UUID"
        )
    return value


def capture_request(route: str, request: dict[str, Any]) -> tuple[str, ...]:
    """Ask SGLang for token IDs and logprobs; return the fields the caller omitted."""
    if route != "chat/completions":
        raise ValueError("capture supports /chat/completions only")
    if request.get("stream"):
        raise ValueError("capture requires stream=false")
    omitted = tuple(field for field in _CAPTURE_FIELDS if not request.get(field))
    request.update(dict.fromkeys(_CAPTURE_FIELDS, True))
    return omitted


def captured_turn(
    request: dict[str, Any], response: dict[str, Any], omitted: tuple[str, ...]
) -> dict[str, Any]:
    """Return the turn to record; strip forced fields from `response` in place."""
    (choice,) = response["choices"]
    turn = {
        "id": response.get("id"),
        "created": response.get("created"),
        "model": request["model"],
        "messages": request["messages"],
        "tools": request.get("tools"),
        "message": choice["message"],
        "finish_reason": choice.get("finish_reason"),
        "prompt_token_ids": choice["prompt_token_ids"],
        "response_token_ids": choice["response_token_ids"],
        "logprobs": [entry["logprob"] for entry in choice["logprobs"]["content"]],
    }
    if len(turn["logprobs"]) != len(turn["response_token_ids"]):
        raise ValueError("sampler returned misaligned logprobs and token IDs")
    if "logprobs" in omitted:
        choice["logprobs"] = None
    if "return_token_ids" in omitted:
        choice.pop("response_token_ids")
        # SGLang also returns prompt IDs for return_token_ids alone.
        if "return_prompt_token_ids" in omitted:
            choice.pop("prompt_token_ids")
    return turn
