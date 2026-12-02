"""Drive the deployed MiniMax-H3 recipe end to end with the stock Tinker SDK.

    PYTHONPATH=~/ben/research-ops:scripts TINKER_API_KEY=... \
        uv run python scripts/minimax_h3_e2e.py <frontend url>
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import tinker
from PIL import Image, ImageDraw
from tinker import AdamParams

from minimax_h3_lora_smoke import clip_datum, log

RECIPE = "minimax-h3-ref2va-lora"
STEPS = 5
PROMPT = "A red ball bounces across a sandy floor under a blue sky."
VIDEOS = {
    "preview": {"duration_seconds": 4.0, "short_edge": 384, "num_inference_steps": 20},
    "large": {"duration_seconds": 5.0, "short_edge": 768, "num_inference_steps": 50},
}
VIDEO = {"prompt": PROMPT, **VIDEOS["preview"]}


def main(url: str, root: str | None = None, size: str = "preview") -> None:
    video = {"prompt": PROMPT, **VIDEOS[size]}
    commit = (
        os.environ.get("SMOKE_COMMIT")
        or subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    )
    common = {"commit": commit, "recipe": RECIPE, "clip_s": 3, "lora_rank": 32}

    def record(event: str, seconds: float, **extra: object) -> None:
        row = {**common, "event": event, "seconds": round(seconds, 2), **extra}
        print(row, flush=True)
        log("h3_e2e", row, root=root)

    service = tinker.ServiceClient(base_url=url)
    models = {m.model_name for m in service.get_server_capabilities().supported_models}
    print("served:", sorted(models), flush=True)

    start = time.perf_counter()
    training = service.create_lora_training_client(base_model=RECIPE, rank=32)
    record("create_training_client", time.perf_counter() - start)

    datum = clip_datum(3, seed=0)
    losses = []
    for step in range(STEPS):
        start = time.perf_counter()
        result = training.forward_backward([datum], "flow_matching").result()
        training.optim_step(AdamParams(learning_rate=1e-4)).result()
        loss = result.metrics["loss:sum"]
        losses.append(loss)
        # The first step includes trainer cold start and weight load.
        record("train_step", time.perf_counter() - start, step=step, loss=loss)

    start = time.perf_counter()
    state = training.save_state("e2e").result().path
    record("save_state", time.perf_counter() - start, path=state)

    start = time.perf_counter()
    sampler = training.save_weights_for_sampler("e2e").result().path
    record("save_weights_for_sampler", time.perf_counter() - start, path=sampler)

    start = time.perf_counter()
    restored = service.create_training_client_from_state(state)
    record("load_state", time.perf_counter() - start)
    before = training.forward([datum], "flow_matching").result().metrics["loss:sum"]
    after = restored.forward([datum], "flow_matching").result().metrics["loss:sum"]
    record("restored_loss_match", 0, loss=before, restored_loss=after)

    sampling = service.create_sampling_client(model_path=sampler)
    prompt = tinker.ModelInput(
        chunks=[
            tinker.types.ImageChunk(data=reference_png(), format="png"),
            tinker.types.EncodedTextChunk(tokens=list(json.dumps(video).encode())),
        ]
    )
    base = service.create_sampling_client(base_model=RECIPE)
    attempts = [("cold", sampling), ("warm", sampling), ("base", base)]
    # A large base-model sample would cold-start a second four-GPU slot.
    if video["short_edge"] >= 768:
        attempts = attempts[:2]
    for attempt, client in attempts:
        start = time.perf_counter()
        response = client.sample(
            prompt, num_samples=1, sampling_params=tinker.SamplingParams(seed=0)
        ).result()
        seconds = time.perf_counter() - start
        mp4 = bytes(response.sequences[0].tokens)
        out = Path(root or ".") / "artifacts/spindle/minimax/samples"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"e2e_{commit}_{attempt}_{video['short_edge']}.mp4"
        path.write_bytes(mp4)
        record(
            f"sample_{attempt}" + ("_large" if video["short_edge"] >= 768 else ""),
            seconds,
            mp4_bytes=len(mp4),
            mp4_header=mp4[4:8].decode("latin-1"),
            path=str(path),
            **{
                k: video[k]
                for k in ("duration_seconds", "short_edge", "num_inference_steps")
            },
        )


def reference_png() -> bytes:
    image = Image.new("RGB", (512, 512), (40, 70, 160))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 380, 512, 512), fill=(200, 180, 120))
    draw.ellipse((196, 220, 316, 340), fill=(220, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


if __name__ == "__main__":
    main(sys.argv[1])
