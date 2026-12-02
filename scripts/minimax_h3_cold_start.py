"""Time the deployed VideoSampler directly: one adapter sample, cold or warm.

    PYTHONPATH=~/ben/research-ops:scripts uv run --no-sync python scripts/minimax_h3_cold_start.py <label>

The inference app must be scaled to zero first for a cold measurement.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import time

import modal

from minimax_h3_e2e import VIDEO, reference_png
from rops.results import log_row

APP = "ro-spindle-minimax-inference-minimax-h3-ref2va-lora"
ADAPTER = ("d0e72d3a5f93fc8e0175430105e58c55", 12)


def main(label: str) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    task = {
        "model_id": ADAPTER[0],
        "publish_version": ADAPTER[1],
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
            "num_samples": 1,
            "sampling_params": {"seed": 0},
        },
    }
    sampler = modal.Cls.from_name(APP, "VideoSampler")()
    start = time.perf_counter()
    result = sampler.sample.remote(task)
    seconds = time.perf_counter() - start
    row = {
        "commit": commit,
        "event": f"direct_{label}",
        "seconds": round(seconds, 2),
        "mp4_bytes": len(result["sequences"][0]["tokens"]),
        **{
            k: VIDEO[k]
            for k in ("duration_seconds", "short_edge", "num_inference_steps")
        },
    }
    print(row, flush=True)
    log_row("spindle", "h3_e2e", row, root=None)


if __name__ == "__main__":
    main(sys.argv[1])
