import json
from pathlib import Path

import pytest
from tinker.proto.response_conv import deserialize_sample_response
from tinker.types import ImageChunk

from spindle.proto.responses import encode_result
from spindle.inference.video import DEFAULT_OPTIONS, video_requests, video_sequence

PNG = b"\x89PNG fake image"


def payload(text: str, images: int = 1, num_samples: int = 1) -> dict:
    chunks = [
        ImageChunk(data=PNG, format="png").model_dump(mode="json")
        for _ in range(images)
    ]
    chunks.append({"type": "encoded_text", "tokens": list(text.encode())})
    return {
        "prompt": {"chunks": chunks},
        "num_samples": num_samples,
        "sampling_params": {"seed": 7, "max_tokens": 1},
    }


def test_json_prompt_sets_options_and_each_sample_gets_its_own_seed(
    tmp_path: Path,
) -> None:
    text = json.dumps(
        {"prompt": "a red ball", "duration_seconds": 4, "short_edge": 384}
    )

    first, second = video_requests(payload(text, num_samples=2), "ref2va", tmp_path)

    assert first["prompt"] == "a red ball"
    assert first["target"] == {
        "short_edge": 384,
        "aspect_ratio": "16:9",
        "duration_seconds": 4.0,
    }
    assert first["num_inference_steps"] == DEFAULT_OPTIONS["num_inference_steps"]
    assert (first["seed"], second["seed"]) == (7, 8)
    [reference] = first["conditions"]
    assert reference["role"] == "reference"
    assert Path(reference["uri"]).read_bytes() == PNG


@pytest.mark.parametrize(
    "family, images, task, roles",
    [
        ("fl2va", 0, "t2va", []),
        ("fl2va", 2, "fl2va", [0, -1]),
    ],
)
def test_fl2va_images_are_first_and_last_frames(
    tmp_path: Path, family: str, images: int, task: str, roles: list[int]
) -> None:
    [request] = video_requests(payload("a red ball", images), family, tmp_path)
    assert request["prompt"] == "a red ball"
    assert request["task"] == task
    assert [c["frame_index"] for c in request["conditions"]] == roles


@pytest.mark.parametrize(
    "prompt, match",
    [
        (payload("a ball", images=0), "needs at least one reference image"),
        (
            payload(json.dumps({"prompt": "a", "fps": 30})),
            r"unknown video options \['fps'\]",
        ),
        (
            {"prompt": {"chunks": [{"type": "encoded_text", "tokens": [151643]}]}},
            "must be UTF-8 bytes",
        ),
        (payload(json.dumps({"short_edge": 384})), 'needs a "prompt" key'),
        (payload("a ball", num_samples=5), "at most 4 samples"),
    ],
)
def test_malformed_video_prompts_say_what_to_fix(
    tmp_path: Path, prompt: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        video_requests(prompt, "ref2va", tmp_path)


def test_sampled_mp4_bytes_survive_the_protobuf_response() -> None:
    video = bytes(range(256)) * 3
    body = encode_result({"type": "sample", "sequences": [video_sequence(video)]})
    assert body is not None
    [sequence] = deserialize_sample_response(body).sequences
    assert bytes(sequence.tokens) == video
