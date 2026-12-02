"""Bring up SGLang diffusion MiniMax-H3 Ref2VA with a Spindle-published adapter.

    PYTHONPATH=~/ben/research-ops:scripts uv run --no-sync modal run --detach --env ben-dev \
        scripts/minimax_h3_sampler_check.py::download
    PYTHONPATH=~/ben/research-ops:scripts uv run --no-sync modal run --detach --env ben-dev \
        scripts/minimax_h3_sampler_check.py --adapter <run>/weight_vNNNNNN
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

from spindle.providers.modal.minimax_h3_image import sampler_image

ASSETS = "/assets/MiniMaxAI/MiniMax-H3"
app = modal.App(
    "ro-spindle-minimax-samplercheck",
    image=sampler_image.add_local_python_source("rops"),
)
assets = modal.Volume.from_name("ro-spindle-minimax-assets")
volumes = {
    "/assets": assets,
    "/bulletin": modal.Volume.from_name("ro-spindle-minimax-bulletin"),
    "/rops": modal.Volume.from_name("research-ops", version=2),
}


@app.function(volumes={"/assets": assets}, cpu=8, memory=16384, timeout=4 * 3600)
def download() -> None:
    from huggingface_hub import snapshot_download

    print("download: started", flush=True)
    start = time.perf_counter()
    snapshot_download(
        "MiniMaxAI/MiniMax-H3", local_dir=ASSETS, allow_patterns=["Ref2VA/*"]
    )
    assets.commit()
    print(f"downloaded Ref2VA in {time.perf_counter() - start:.0f} s", flush=True)


def reference_image(path: Path) -> None:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (512, 512), (40, 70, 160))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 380, 512, 512), fill=(200, 180, 120))
    draw.ellipse((196, 220, 316, 340), fill=(220, 30, 30))
    image.save(path)


@app.function(gpu="H200", cpu=16, memory=262144, volumes=volumes, timeout=3600)
def check(adapter: str, commit: str, short_edge: int, steps: int) -> None:
    from sglang.multimodal_gen import DiffGenerator

    from rops.results import log_row

    scratch = Path("/root/scratch")
    scratch.mkdir(exist_ok=True)
    reference = scratch / "reference.png"
    reference_image(reference)
    print("enter: loading generator", flush=True)
    start = time.perf_counter()
    generator = DiffGenerator.from_pretrained(
        model_path=ASSETS, model_variant="ref2va", num_gpus=1
    )
    load_s = time.perf_counter() - start

    def generate(name: str) -> tuple[float, bytes]:
        start = time.perf_counter()
        result = generator.generate(
            sampling_params_kwargs={
                "prompt": "A red ball bounces across a sandy floor under a blue sky.",
                "seed": 0,
                "num_inference_steps": steps,
                "task": "ref2va",
                "conditions": [
                    {"type": "image", "uri": str(reference), "role": "reference"}
                ],
                "target": {
                    "short_edge": short_edge,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 4.0,
                },
                "reference_resize_mode": "match",
                "output_path": str(scratch),
                "output_file_name": name,
            }
        )
        seconds = time.perf_counter() - start
        path = Path(result.output_file_path)
        return seconds, path.read_bytes()

    base_s, base = generate("base")
    lora_start = time.perf_counter()
    generator.set_lora("adapter", f"/bulletin/{adapter}", merge_mode="dynamic")
    set_lora_s = time.perf_counter() - lora_start
    lora_s, tuned = generate("lora")
    out = Path("/rops/artifacts/spindle/minimax/samples")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"check_{short_edge}_{steps}_base.mp4").write_bytes(base)
    (out / f"check_{short_edge}_{steps}_lora.mp4").write_bytes(tuned)
    import torch

    row = {
        "commit": commit,
        "short_edge": short_edge,
        "steps": steps,
        "duration_s": 4.0,
        "load_s": round(load_s, 1),
        "base_s": round(base_s, 1),
        "set_lora_s": round(set_lora_s, 1),
        "lora_s": round(lora_s, 1),
        "base_bytes": len(base),
        "lora_bytes": len(tuned),
        "outputs_differ": base != tuned,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "loras": str(generator.list_loras())[:300],
    }
    print(row, flush=True)
    log_row("spindle", "h3_sampler_check", row, root="/rops")
    volumes["/rops"].commit()


def render_quality(num_gpus: int, commit: str) -> None:
    """MiniMax's published setting (768p, 5 s, 50 steps), base model, timed twice."""
    from sglang.multimodal_gen import DiffGenerator

    from rops.results import log_row

    scratch = Path("/root/scratch")
    scratch.mkdir(exist_ok=True)
    reference = scratch / "reference.png"
    reference_image(reference)
    print("enter: loading generator", flush=True)
    start = time.perf_counter()
    extra = {"ulysses_degree": num_gpus} if num_gpus > 1 else {}
    generator = DiffGenerator.from_pretrained(
        model_path=ASSETS, model_variant="ref2va", num_gpus=num_gpus, **extra
    )
    load_s = time.perf_counter() - start
    times = []
    for attempt in range(2):
        start = time.perf_counter()
        result = generator.generate(
            sampling_params_kwargs={
                "prompt": "A red ball bounces across a sandy floor under a blue sky.",
                "seed": 0,
                "num_inference_steps": 50,
                "task": "ref2va",
                "conditions": [
                    {"type": "image", "uri": str(reference), "role": "reference"}
                ],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 5.0,
                },
                "reference_resize_mode": "match",
                "output_path": str(scratch),
                "output_file_name": f"q{attempt}",
            }
        )
        times.append(round(time.perf_counter() - start, 1))
    out = Path("/rops/artifacts/spindle/minimax/samples")
    out.mkdir(parents=True, exist_ok=True)
    video = Path(result.output_file_path).read_bytes()
    (out / f"quality_768_50_{num_gpus}gpu.mp4").write_bytes(video)
    row = {
        "commit": commit,
        "num_gpus": num_gpus,
        "short_edge": 768,
        "steps": 50,
        "duration_s": 5.0,
        "load_s": round(load_s, 1),
        "first_s": times[0],
        "second_s": times[1],
        "mp4_bytes": len(video),
    }
    print(row, flush=True)
    log_row("spindle", "h3_sampler_quality", row, root="/rops")
    volumes["/rops"].commit()


@app.function(gpu="H200", cpu=16, memory=262144, volumes=volumes, timeout=3600)
def quality_1(commit: str) -> None:
    render_quality(1, commit)


@app.function(gpu="H200:4", cpu=32, memory=524288, volumes=volumes, timeout=3600)
def quality_4(commit: str) -> None:
    render_quality(4, commit)


@app.local_entrypoint()
def quality() -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    calls = [quality_1.spawn(commit), quality_4.spawn(commit)]
    for call in calls:
        call.get()


@app.local_entrypoint()
def main(adapter: str, short_edge: int = 384, steps: int = 20) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    check.remote(
        adapter, commit or os.environ.get("SMOKE_COMMIT", ""), short_edge, steps
    )
