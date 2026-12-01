"""Measure MiniMax-H3 LoRA training through Spindle's backend on one H200.

    modal run --detach scripts/minimax_h3_lora_smoke.py            # GPU smoke
    modal run scripts/minimax_h3_lora_smoke.py::transport          # CPU codec timing only

Datums are synthetic but shaped like real 768p clips, so step time, memory
and transport cost match production sizes; the loss curve only shows that
gradients reach the adapter.
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import modal
import numpy as np
from tinker import Datum, ModelInput, TensorData

T = TypeVar("T")

APP_NAME = "ro-spindle-minimax-smoke"
BASE_MODEL = "MiniMaxAI/MiniMax-H3"
ROPS = "/rops"
ARTIFACTS = f"{ROPS}/artifacts/spindle/minimax"
CLIP_SECONDS = (3, 5, 10, 15)
TEXT_ROWS = 512
VIDEO_ROWS_PER_LATENT_FRAME = (768 // 32) * (1344 // 32)
AUDIO_ROWS_PER_SECOND = 40

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.10.0",
        "diffusers==0.43.0",
        "peft==0.18.1",
        "accelerate==1.13.0",
        "safetensors",
        "huggingface-hub",
        "tinker==0.33.1",
        "stitch @ git+https://github.com/modal-projects/stitch.git@d9f681fd894b02257da129ec3483a977659cd7ab",
        "fastapi",
        "httpx",
        "opentelemetry-sdk==1.43.0",
        "opentelemetry-exporter-otlp-proto-http==1.43.0",
        "protobuf>=5.29",
        "pydantic>=2.13.4",
        "xxhash",
        "zstandard",
        "numpy",
    )
    .env({"HF_HUB_CACHE": "/hf", "HF_HUB_OFFLINE": "1"})
)
image = base_image.add_local_python_source("spindle", "rops")
app = modal.App(APP_NAME, image=image)
hf_cache = modal.Volume.from_name("huggingface-cache")
rops_volume = modal.Volume.from_name("research-ops", version=2)
VOLUMES = {"/hf": hf_cache.read_only(), ROPS: rops_volume}


def weights_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(BASE_MODEL, allow_patterns=["Ref2VA/transformer/*"]))


def clip_datum(seconds: int, seed: int = 0) -> Datum:
    """A flow-matching datum laid out like a 768x1344 clip: [text | audio | video]."""
    rng = np.random.default_rng(seed)
    latent_frames = seconds * 24 // 4 + 1
    video_rows = latent_frames * VIDEO_ROWS_PER_LATENT_FRAME
    audio_rows = seconds * AUDIO_ROWS_PER_SECOND
    rows = TEXT_ROWS + audio_rows + video_rows
    t, h, w = np.meshgrid(
        np.arange(latent_frames),
        np.arange(768 // 32),
        np.arange(1344 // 32),
        indexing="ij",
    )
    positions = np.zeros((rows, 3), dtype=np.int64)
    positions[TEXT_ROWS : TEXT_ROWS + audio_rows, 0] = np.arange(audio_rows)
    positions[TEXT_ROWS + audio_rows :] = np.stack([t, h, w], -1).reshape(-1, 3)
    tags = np.repeat([1, 2, 0], [TEXT_ROWS, audio_rows, video_rows])

    def floats(*shape: int) -> TensorData:
        return TensorData(
            data=rng.standard_normal(shape, dtype=np.float32), dtype="float32"
        )

    def ints(values: np.ndarray) -> TensorData:
        return TensorData.from_numpy(values.astype(np.int64))

    return Datum(
        model_input=ModelInput(chunks=[]),
        loss_fn_inputs={
            "hidden_states": floats(video_rows, 96),
            "audio_hidden_states": floats(audio_rows, 32),
            "encoder_hidden_states": floats(TEXT_ROWS, 5120),
            "timestep": TensorData(
                data=np.array([0.6, 0.4], dtype=np.float32), dtype="float32"
            ),
            "timestep_indices": ints((tags == 2).astype(np.int64)),
            "token_tags": ints(tags),
            "position_ids": ints(positions),
            "text_indices": ints(np.arange(TEXT_ROWS)),
            "audio_indices": ints(np.arange(TEXT_ROWS, TEXT_ROWS + audio_rows)),
            "video_indices": ints(np.arange(TEXT_ROWS + audio_rows, rows)),
            "video_target": floats(video_rows, 96),
            "audio_target": floats(audio_rows, 32),
        },
    )


def through_spindle_transport(
    datum: Datum, model_id: str = "smoke"
) -> tuple[object, dict[str, float]]:
    """Send a datum along the path a Tinker client request takes into the backend."""
    import zstandard
    from tinker.proto.request_conv import forward_backward_request_to_proto
    from tinker.types import ForwardBackwardInput, ForwardBackwardRequest

    from spindle.engine.ingress import decode_forward_backward
    from spindle.engine.training_transport import decode_payload, encode_payload

    timings: dict[str, float] = {}

    def timed(stage: str, fn: Callable[..., T], *args: object) -> T:
        start = time.perf_counter()
        result = fn(*args)
        timings[f"{stage}_s"] = round(time.perf_counter() - start, 3)
        return result

    request = ForwardBackwardRequest(
        forward_backward_input=ForwardBackwardInput(
            data=[datum], loss_fn="flow_matching"
        ),
        model_id=model_id,
        seq_id=1,
    )
    body = timed(
        "sdk_encode",
        lambda: forward_backward_request_to_proto(request).SerializeToString(),
    )
    compressed = timed("sdk_zstd", zstandard.ZstdCompressor().compress, body)
    _, _, _, payload = timed(
        "ingress_decode", decode_forward_backward, body, "application/x-protobuf"
    )
    wire = timed("transport_encode", encode_payload, payload)
    decoded = timed("transport_decode", decode_payload, wire)
    timings |= {
        "request_mb": round(len(body) / 1e6, 1),
        "request_zstd_mb": round(len(compressed) / 1e6, 1),
        "transport_mb": round(len(wire) / 1e6, 1),
    }
    return decoded.data[0], timings


def log(table: str, row: dict, root: str | None = ROPS) -> None:
    from rops.results import log_row

    log_row(
        "spindle",
        table,
        {"commit": os.environ.get("SMOKE_COMMIT", ""), **row},
        root=root,
    )
    if root == ROPS:
        rops_volume.commit()


@app.function(cpu=8, memory=65536, volumes=VOLUMES, timeout=3600)
def transport() -> None:
    for seconds in CLIP_SECONDS:
        _, timings = through_spindle_transport(clip_datum(seconds))
        log("h3_transport", {"clip_s": seconds, "where": "modal_cpu8", **timings})
        print(seconds, timings, flush=True)


@app.function(gpu="H200", cpu=16, memory=262144, volumes=VOLUMES, timeout=3 * 3600)
def smoke(run_id: str, commit: str, loss_steps: int = 30) -> None:
    import torch
    from tinker import AdamParams, LoraConfig

    from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
    from spindle.backends.minimax_h3_lora import (
        H3BackendConfig,
        MiniMaxH3LoraBackend,
        load_transformer,
    )

    os.environ |= {
        "SMOKE_COMMIT": commit,
        "SPINDLE_CHECKPOINT_VOLUME": "research-ops",
        "SPINDLE_BULLETIN_VOLUME": "research-ops",
        "SPINDLE_BULLETIN_ROOT": f"{ARTIFACTS}/{run_id}/bulletin",
    }
    common = {
        "run": run_id,
        "gpu": "H200",
        "model": BASE_MODEL,
        "family": "ref2va",
        "lora_rank": 32,
    }
    torch.cuda.set_device(0)
    start = time.perf_counter()
    model = load_transformer(weights_dir(), "ref2va")
    load_s = time.perf_counter() - start
    config = H3BackendConfig(
        checkpoint_dir=Path(f"{ARTIFACTS}/{run_id}/checkpoints"),
        hf_checkpoint=weights_dir(),
    )
    backend = MiniMaxH3LoraBackend(config, model, base_model=BASE_MODEL)
    spec = ModelSpec(BASE_MODEL, "lora", LoraConfig(rank=32, seed=0))
    backend.accept_model("smoke", spec)
    log(
        "h3_lora_events",
        {
            **common,
            "event": "load",
            "seconds": round(load_s, 1),
            "gpu_mem_gb": round(torch.cuda.memory_allocated() / 2**30, 1),
        },
    )
    adam = AdamParams(learning_rate=1e-4)

    def step(datum: Datum) -> float:
        batch = ForwardBatch((ForwardItem("smoke", (datum,)),), "flow_matching")
        (output,) = backend.forward_backward(batch)
        backend.optim_step(("smoke",), adam)
        return output.metrics["loss:sum"]

    for seconds in CLIP_SECONDS:
        datum, timings = through_spindle_transport(clip_datum(seconds))
        torch.cuda.reset_peak_memory_stats()
        row = {
            **common,
            "clip_s": seconds,
            "rows": len(datum.loss_fn_inputs["token_tags"].data),
            **timings,
        }
        try:
            step(datum)
            torch.cuda.synchronize()
            times = []
            for _ in range(3):
                begin = time.perf_counter()
                step(datum)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - begin)
            row |= {"status": "ok", "s_per_step": round(float(np.median(times)), 2)}
        except torch.OutOfMemoryError:
            row |= {"status": "oom"}
            backend.adapters["smoke"].optimizer.zero_grad(set_to_none=True)
            backend.adapters["smoke"].accumulating = False
        row["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        log("h3_lora_step", row)
        print(row, flush=True)
        torch.cuda.empty_cache()

    datum, _ = through_spindle_transport(clip_datum(3, seed=1))
    for index in range(loss_steps):
        log("h3_lora_loss", {**common, "clip_s": 3, "step": index, "loss": step(datum)})

    for event, action in (
        (
            "checkpoint_capture",
            lambda: backend.capture_checkpoint(
                "smoke", "ckpt", destination="final", include_optimizer=True
            ),
        ),
        ("checkpoint_persist", lambda: backend.persist_checkpoint("ckpt", "final")),
        (
            "checkpoint_load",
            lambda: backend.load_checkpoint(
                "smoke", f"{config.checkpoint_dir}/final/smoke", restore_optimizer=True
            ),
        ),
        (
            "sampler_capture",
            lambda: backend.capture_sampler_snapshot("smoke", "pub", 1),
        ),
        ("sampler_publish", lambda: backend.publish_sampler_snapshot("pub")),
    ):
        begin = time.perf_counter()
        action()
        log(
            "h3_lora_events",
            {
                **common,
                "event": event,
                "seconds": round(time.perf_counter() - begin, 2),
            },
        )


@app.local_entrypoint()
def main(loss_steps: int = 30) -> None:
    run_id = f"smoke-{time.strftime('%Y%m%d-%H%M')}-{uuid.uuid4().hex[:4]}"
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    call = smoke.spawn(run_id, commit, loss_steps)
    print(f"spawned {run_id}: {call.object_id}")
