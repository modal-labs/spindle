"""Train MiniMax-H3 LoRA with the sequence split across GPUs (diffusers Ulysses context parallelism).

    PYTHONPATH=~/ben/research-ops:scripts modal run --detach scripts/minimax_h3_context_parallel.py --gpus 2

Rank 0 first takes one single-GPU step on a 3 s clip as the reference; the
split step on the same clip must give the same loss and adapter gradient once
the ranks' gradients are summed. Then 10 s and 15 s clips are timed.
"""

from __future__ import annotations

import os
import subprocess
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import modal
import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from tinker import Datum

    from spindle.backends.minimax_h3_lora import MiniMaxH3LoraBackend

from minimax_h3_lora_smoke import (
    BASE_MODEL,
    VOLUMES,
    weights_dir,
    clip_datum,
    image,
    log,
)

app = modal.App(
    "ro-spindle-minimax-cp",
    image=image.add_local_python_source("minimax_h3_lora_smoke"),
)
TIMED_CLIPS = (10, 15)


def adapter_gradient(backend: MiniMaxH3LoraBackend) -> torch.Tensor:
    return torch.cat(
        [p.grad.flatten().float() for p in backend._adapter_parameters("slot0")]
    )


def worker(rank: int, world: int, commit: str) -> None:
    try:
        run_worker(rank, world, commit)
    except BaseException:
        print(f"rank {rank} failed:\n{traceback.format_exc()[-1500:]}", flush=True)
        raise


def run_worker(rank: int, world: int, commit: str) -> None:
    from diffusers import ContextParallelConfig
    from tinker import AdamParams, LoraConfig

    from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
    from spindle.backends.minimax_h3_lora import (
        H3BackendConfig,
        MiniMaxH3LoraBackend,
        load_transformer,
    )

    os.environ |= {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29555",
        "SMOKE_COMMIT": commit,
    }
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    model = load_transformer(weights_dir(), "ref2va")
    backend = MiniMaxH3LoraBackend(
        H3BackendConfig(checkpoint_dir=Path("/unused"), hf_checkpoint=weights_dir()),
        model,
        base_model=BASE_MODEL,
    )
    backend.accept_model(
        "cp", ModelSpec(BASE_MODEL, "lora", LoraConfig(rank=32, seed=0))
    )
    common = {
        "gpu": "H200",
        "gpus": world,
        "ulysses_degree": world,
        "model": BASE_MODEL,
        "lora_rank": 32,
    }

    def forward_backward(datum: Datum) -> float:
        batch = ForwardBatch((ForwardItem("cp", (datum,)),), "flow_matching")
        loss = backend.forward_backward(batch)[0].metrics["loss:sum"]
        for param in backend._adapter_parameters("slot0"):
            dist.all_reduce(param.grad)
        return loss

    check = clip_datum(3, seed=2)
    if rank == 0:
        single_loss = backend.forward_backward(
            ForwardBatch((ForwardItem("cp", (check,)),), "flow_matching")
        )[0].metrics["loss:sum"]
        single_grad = adapter_gradient(backend)
        backend.adapters["cp"].optimizer.zero_grad(set_to_none=True)
        backend.adapters["cp"].accumulating = False
    dist.barrier()

    model.enable_parallelism(config=ContextParallelConfig(ulysses_degree=world))
    split_loss = forward_backward(check)
    if rank == 0:
        split_grad = adapter_gradient(backend)
        log(
            "h3_cp",
            {
                **common,
                "clip_s": 3,
                "check": "vs_single_gpu",
                "loss_rel_diff": round(abs(split_loss - single_loss) / single_loss, 6),
                "grad_cosine": round(
                    torch.nn.functional.cosine_similarity(
                        split_grad, single_grad, dim=0
                    ).item(),
                    6,
                ),
                "grad_norm_ratio": round(
                    (split_grad.norm() / single_grad.norm()).item(), 5
                ),
            },
        )
    backend.adapters["cp"].optimizer.zero_grad(set_to_none=True)
    backend.adapters["cp"].accumulating = False

    adam = AdamParams(learning_rate=1e-4)
    for seconds in TIMED_CLIPS:
        datum = clip_datum(seconds)
        torch.cuda.reset_peak_memory_stats()
        row = {**common, "clip_s": seconds, "check": "timing"}
        try:
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                dist.barrier()
                begin = time.perf_counter()
                forward_backward(datum)
                backend.optim_step(("cp",), adam)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - begin)
            row |= {"status": "ok", "s_per_step": round(min(times[1:]), 2)}
        except torch.OutOfMemoryError:
            row |= {"status": "oom"}
        peak = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device="cuda")
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        row["peak_mem_gb_max_rank"] = round(peak.item(), 1)
        if rank == 0:
            log("h3_cp", row)
            print(row, flush=True)
        if row["status"] == "oom":
            break
    dist.destroy_process_group()


@app.function(gpu="H200:4", cpu=32, memory=524288, volumes=VOLUMES, timeout=2 * 3600)
def context_parallel_4(commit: str) -> None:
    torch.multiprocessing.spawn(worker, args=(4, commit), nprocs=4)


@app.function(gpu="H200:2", cpu=16, memory=393216, volumes=VOLUMES, timeout=2 * 3600)
def context_parallel_2(commit: str) -> None:
    torch.multiprocessing.spawn(worker, args=(2, commit), nprocs=2)


@app.local_entrypoint()
def main(gpus: int = 2) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    function = {2: context_parallel_2, 4: context_parallel_4}[gpus]
    print(f"spawned {gpus} GPUs: {function.spawn(commit).object_id}")
