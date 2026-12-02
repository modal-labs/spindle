"""Alternate two adapters through the deployed VideoSampler slots, two rounds at once.

PYTHONPATH=~/ben/research-ops:scripts uv run --no-sync python scripts/minimax_h3_routing.py
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import modal

from minimax_h3_e2e import VIDEO, reference_png
from rops.results import log_row
from spindle.inference.video import sampler_slot

APP = "ro-spindle-minimax-inference-minimax-h3-ref2va-lora"
SLOTS = 2
ADAPTERS = (
    ("a1a6c45fc9ac9eec4413f0045a390d26", 12),
    ("d0e72d3a5f93fc8e0175430105e58c55", 12),
)


def sample(model_id: str, version: int) -> tuple[int, float]:
    task = {
        "model_id": model_id,
        "publish_version": version,
        "payload": {
            "prompt": {
                "chunks": [
                    {
                        "type": "image",
                        "format": "png",
                        "data": base64.b64encode(reference_png()).decode(),
                    },
                    {
                        "type": "encoded_text",
                        "tokens": list(json.dumps(VIDEO).encode()),
                    },
                ]
            },
            "sampling_params": {"seed": 0},
        },
    }
    slot = sampler_slot(model_id, version, SLOTS)
    sampler = modal.Cls.from_name(APP, "VideoSampler")(slot=slot)
    start = time.perf_counter()
    sampler.sample.remote(task)
    return slot, time.perf_counter() - start


def main() -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    with ThreadPoolExecutor(2) as pool:
        for round_ in range(2):
            for (model_id, version), (slot, seconds) in zip(
                ADAPTERS, pool.map(lambda a: sample(*a), ADAPTERS)
            ):
                row = {
                    "commit": commit,
                    "event": f"routing_round{round_}",
                    "adapter": f"{model_id[:8]}/{version}",
                    "slot": slot,
                    "seconds": round(seconds, 2),
                }
                print(row, flush=True)
                log_row("spindle", "h3_e2e", row, root=None)


if __name__ == "__main__":
    main()
