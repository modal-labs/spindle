"""Train the deployed recipe's backend on its own image, weights and resolved settings.

    PYTHONPATH=~/ben/research-ops:scripts modal run --env ben-dev scripts/minimax_h3_deploy_check.py

Everything a deployed trainer does except the frontend HTTP hop: the settings
come from DeploymentConfig.create, the image is the recipe's trainer image and
the weights are the ones `spindle deploy` downloaded.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

from spindle.deployments import DeploymentConfig
from spindle.providers.modal.deployment_apps import image_for

# Containers get the computed config as JSON; config sources stay local.
if modal.is_local():
    from minimax_h3_ben_dev import config as recipe

    deployment = DeploymentConfig.create(recipe)
app = modal.App(
    "ro-spindle-minimax-deploycheck",
    image=image_for("minimax_h3", "diffusers-0.43.0").add_local_python_source(
        "rops", "minimax_h3_lora_smoke"
    ),
)
volumes = {
    "/assets": modal.Volume.from_name("ro-spindle-minimax-assets"),
    "/checkpoints": modal.Volume.from_name("ro-spindle-minimax-checkpoints"),
    "/rops": modal.Volume.from_name("research-ops", version=2),
}


@app.function(gpu="H200", cpu=16, memory=262144, volumes=volumes, timeout=3600)
def check(config_json: str, commit: str) -> None:
    import torch
    from tinker import AdamParams, LoraConfig

    from minimax_h3_lora_smoke import clip_datum, log
    from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
    from spindle.backends.minimax_h3_lora import (
        H3BackendConfig,
        MiniMaxH3LoraBackend,
        load_transformer,
    )

    saved = DeploymentConfig.model_validate_json(config_json)
    os.environ |= {
        "SPINDLE_BACKEND_CONFIG": json.dumps(saved.trainer_settings),
        "SPINDLE_CHECKPOINT_VOLUME": "ro-spindle-minimax-checkpoints",
        "SMOKE_COMMIT": commit,
    }
    config = H3BackendConfig.from_env()
    start = time.perf_counter()
    model = load_transformer(config.hf_checkpoint, config.family)
    load_s = time.perf_counter() - start
    backend = MiniMaxH3LoraBackend(config, model, base_model=saved.model)
    backend.accept_model("check", ModelSpec(saved.model, "lora", LoraConfig(rank=32)))
    datum = clip_datum(3)
    times, losses = [], []
    for _ in range(3):
        start = time.perf_counter()
        batch = ForwardBatch((ForwardItem("check", (datum,)),), "flow_matching")
        losses.append(backend.forward_backward(batch)[0].metrics["loss:sum"])
        backend.optim_step(("check",), AdamParams(learning_rate=1e-4))
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    row = {
        "recipe": saved.name,
        "image": saved.recipe.trainer_image,
        "weights": str(config.hf_checkpoint),
        "load_s": round(load_s, 1),
        "s_per_step": round(min(times[1:]), 2),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "losses": json.dumps([round(loss, 4) for loss in losses]),
        "shards": len(list(Path(config.hf_checkpoint).glob("Ref2VA/transformer/*.safetensors"))),
    }
    print(row, flush=True)
    log("h3_deploy_check", row)


@app.local_entrypoint()
def main() -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    check.remote(deployment.model_dump_json(), commit)
