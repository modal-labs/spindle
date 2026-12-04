"""Map Tinker sample requests to MiniMax-H3 video generation and back.

The prompt's encoded_text tokens are UTF-8 bytes: either the text prompt, or a
JSON object with a "prompt" key and any of VIDEO_OPTIONS. Image chunks are
reference images (ref2va) or first and last frames (fl2va). Each sampled
sequence's tokens are the bytes of one MP4 file.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

VIDEO_OPTIONS = {
    "duration_seconds",
    "short_edge",
    "aspect_ratio",
    "num_inference_steps",
}
# MiniMax's published canvas; requests this large use the multi-GPU sampler if any.
LARGE_SHORT_EDGE = 768
# Clips render one after another on one GPU, within one request's timeout.
MAX_VIDEO_SAMPLES = 4
DEFAULT_OPTIONS = {
    "duration_seconds": 5.0,
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "num_inference_steps": 50,
}


def video_requests(
    payload: dict[str, Any], family: str, scratch: Path
) -> list[dict[str, Any]]:
    """Build one SGLang generate request per sample; images are written to scratch."""
    text = bytearray()
    images: list[str] = []
    for chunk in payload["prompt"].get("chunks") or ():
        if chunk.get("type") == "encoded_text":
            tokens = chunk["tokens"]
            if not all(isinstance(t, int) and 0 <= t < 256 for t in tokens):
                raise ValueError("video prompt tokens must be UTF-8 bytes (0-255)")
            text.extend(tokens)
        elif chunk.get("type") == "image":
            path = scratch / f"image{len(images)}.{chunk['format']}"
            path.write_bytes(base64.b64decode(chunk["data"]))
            images.append(str(path))
        else:
            raise ValueError(f"unsupported video prompt chunk: {chunk.get('type')!r}")
    prompt, options = _prompt_and_options(text.decode("utf-8"))
    params = payload.get("sampling_params") or {}
    seed = int(params.get("seed") or 0)
    request = {
        "prompt": prompt,
        "num_inference_steps": int(options["num_inference_steps"]),
        "target": {
            "short_edge": int(options["short_edge"]),
            "aspect_ratio": str(options["aspect_ratio"]),
            "duration_seconds": float(options["duration_seconds"]),
        },
        **_conditions(family, images),
        "output_path": str(scratch),
    }
    num_samples = int(payload.get("num_samples", 1))
    if num_samples > MAX_VIDEO_SAMPLES:
        raise ValueError(
            f"video sampling renders at most {MAX_VIDEO_SAMPLES} samples per request"
        )
    return [
        {**request, "seed": seed + index, "output_file_name": f"sample{index}"}
        for index in range(num_samples)
    ]


def is_large_video(payload: dict[str, Any]) -> bool:
    text = bytes(
        token
        for chunk in payload["prompt"].get("chunks") or ()
        if chunk.get("type") == "encoded_text"
        for token in chunk["tokens"]
    )
    _, options = _prompt_and_options(text.decode("utf-8"))
    return int(options["short_edge"]) >= LARGE_SHORT_EDGE


def sampler_slot(model_id: str | None, version: int | None, slots: int) -> int:
    """The sampler container for an adapter version, so repeat requests skip the adapter switch."""
    key = "base" if model_id is None else f"{model_id}/{version}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % slots


def video_sequence(video: bytes) -> dict[str, Any]:
    return {"stop_reason": "stop", "tokens": list(video)}


def _prompt_and_options(text: str) -> tuple[str, dict[str, Any]]:
    if not text.lstrip().startswith("{"):
        return text, DEFAULT_OPTIONS
    request = json.loads(text)
    if "prompt" not in request:
        raise ValueError('a JSON video prompt needs a "prompt" key')
    unknown = set(request) - VIDEO_OPTIONS - {"prompt"}
    if unknown:
        raise ValueError(
            f"unknown video options {sorted(unknown)}; use {sorted(VIDEO_OPTIONS)}"
        )
    return str(request.pop("prompt")), DEFAULT_OPTIONS | request


def _conditions(family: str, images: list[str]) -> dict[str, Any]:
    if family == "ref2va":
        if not images:
            raise ValueError("ref2va sampling needs at least one reference image chunk")
        references = [
            {"type": "image", "uri": uri, "role": "reference"} for uri in images
        ]
        return {
            "task": "ref2va",
            "conditions": references,
            "reference_resize_mode": "match",
        }
    if len(images) > 2:
        raise ValueError("fl2va sampling takes at most a first and a last frame")
    keyframes = [
        {"type": "image", "uri": uri, "role": "keyframe", "frame_index": index}
        for uri, index in zip(images, (0, -1))
    ]
    return {"task": "fl2va" if keyframes else "t2va", "conditions": keyframes}
