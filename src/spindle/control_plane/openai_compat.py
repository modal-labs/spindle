"""Request shaping for Tinker's OpenAI-compatible inference API."""

from __future__ import annotations

import json
from typing import Any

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
# Tinker ignores fields it does not document. Dropping them also keeps callers
# from setting engine fields such as lora_path.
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
    """Split a model field into (base model, sampler checkpoint path)."""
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
    """Wrap an engine error in OpenAI's {"error": {...}} shape."""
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
