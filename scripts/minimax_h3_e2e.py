"""Drive the deployed MiniMax-H3 recipe end to end with the stock Tinker SDK.

    PYTHONPATH=~/ben/research-ops:scripts TINKER_API_KEY=... \
        uv run python scripts/minimax_h3_e2e.py <frontend url>
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import tinker
from tinker import AdamParams

from minimax_h3_lora_smoke import clip_datum, log

RECIPE = "minimax-h3-ref2va-lora"
STEPS = 5


def main(url: str, root: str | None = None) -> None:
    commit = os.environ.get("SMOKE_COMMIT") or subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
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
    before = training.forward(
        [datum], "flow_matching"
    ).result().metrics["loss:sum"]
    after = restored.forward([datum], "flow_matching").result().metrics["loss:sum"]
    record("restored_loss_match", 0, loss=before, restored_loss=after)

    start = time.perf_counter()
    try:
        service.create_sampling_client(base_model=RECIPE).sample(
            tinker.ModelInput.from_ints([1, 2, 3]),
            num_samples=1,
            sampling_params=tinker.SamplingParams(max_tokens=1),
        ).result()
        message = "sampling unexpectedly succeeded"
    except Exception as exc:
        message = str(exc)[:300]
    record("sample_rejected", time.perf_counter() - start, message=message)


if __name__ == "__main__":
    main(sys.argv[1])
