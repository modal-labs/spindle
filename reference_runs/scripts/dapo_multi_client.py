"""Independent DAPO clients with sampler publication before every RL iteration."""

import argparse
import dataclasses
import importlib.metadata
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import cast

import tinker
from huggingface_hub import hf_hub_download
from tinker import types
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from dapo_math import Config, Problem, datum, sample, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tokenizer", required=True, nargs=2, metavar=("MODEL", "REVISION")
    )
    parser.add_argument("--trust-tokenizer-code", action="store_true")
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=6)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--samples-per-group", type=int, default=4)
    parser.add_argument("--max-response-tokens", type=int, default=2048)
    args = parser.parse_args()
    if (
        min(
            args.clients,
            args.total_steps,
            args.groups,
            args.samples_per_group,
            args.max_response_tokens,
        )
        < 1
    ):
        parser.error("workload sizes must be positive")
    if args.samples_per_group < 2:
        parser.error("GRPO requires at least two samples per group")
    config = Config(
        model=args.tokenizer[0],
        tokenizer_revision=args.tokenizer[1],
        updates=args.total_steps,
        groups=args.groups,
        samples_per_group=args.samples_per_group,
        max_response_tokens=args.max_response_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)
    write_lock = threading.Lock()
    failed = threading.Event()

    def record(event: str, **fields: object) -> None:
        line = json.dumps(
            {"time": time.time(), "event": event, **fields}, allow_nan=False
        )
        with write_lock, args.output.open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(
            config.model, revision=config.tokenizer_revision, trust_remote_code=True
        )
        if args.trust_tokenizer_code
        else PreTrainedTokenizerFast.from_pretrained(
            config.model, revision=config.tokenizer_revision
        ),
    )
    dataset = hf_hub_download(
        config.dataset,
        config.dataset.split("/")[-1] + ".jsonl",
        repo_type="dataset",
        revision=config.dataset_revision,
    )
    rows = [json.loads(line) for line in Path(dataset).read_text().splitlines()]
    problems: list[list[Problem]] = [
        [
            (
                tokenizer.apply_chat_template(
                    row["prompt"],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=config.enable_thinking,
                    return_dict=False,
                ),
                row["label"],
            )
            for row in random.Random(config.seed + index).sample(
                rows, config.updates * config.groups
            )
        ]
        for index in range(args.clients)
    ]
    service = tinker.ServiceClient()
    adam = types.AdamParams(learning_rate=config.learning_rate)
    record(
        "run",
        config=dataclasses.asdict(config),
        clients=args.clients,
        adam=adam.model_dump(),
        tinker_sdk=importlib.metadata.version("tinker"),
        recipe=args.base_model,
    )
    training: list[tinker.TrainingClient] = []
    for index in range(args.clients):
        training.append(
            service.create_lora_training_client(
                args.base_model, config.lora_rank, seed=config.seed + index
            )
        )
        record("client_created", client=index)
    record("clients_ready", clients=len(training))

    def run_client(index: int) -> dict[str, int | float]:
        client_config = dataclasses.replace(config, seed=config.seed + index)
        client = training[index]
        paths: set[str] = set()
        total_tokens = 0
        nonzero_updates = 0
        started = time.monotonic()

        def publish(name: str) -> tinker.SamplingClient:
            path = client.save_weights_for_sampler(name).result().path
            if path in paths:
                raise ValueError(f"Client {index} reused sampler version {path}")
            paths.add(path)
            record("publication", client=index, name=name, path=path)
            return service.create_sampling_client(model_path=path)

        try:
            for step in range(1, config.updates + 1):
                if failed.is_set():
                    raise RuntimeError("Another RL client failed")
                start = time.monotonic()
                sampler = publish(f"iteration-{step}")
                published = time.monotonic()
                first = (step - 1) * config.groups
                groups = sample(
                    sampler,
                    problems[index][first : first + config.groups],
                    config.samples_per_group,
                    client_config,
                    tokenizer,
                )
                sampled = time.monotonic()
                batch = [
                    datum(prompt, sequence, reward - mean(rewards))
                    for prompt, sequences, rewards in groups
                    for sequence, reward in zip(sequences, rewards, strict=True)
                ]
                if not batch:
                    raise ValueError(f"Client {index} produced no training samples")
                forward = client.forward_backward(batch, config.loss).result()
                forwarded = time.monotonic()
                optimizer = client.optim_step(adam).result()
                done = time.monotonic()
                metrics = optimizer.metrics or {}
                norm = metrics.get("grad_norm:mean", 0.0)
                if (
                    not math.isfinite(norm)
                    or metrics.get("update_successful:mean", 1.0) != 1.0
                ):
                    raise ValueError(f"Client {index} update {step} failed: {metrics}")
                nonzero_updates += norm > 0
                tokens = sum(
                    len(sequence.tokens)
                    for _, sequences, _ in groups
                    for sequence in sequences
                )
                total_tokens += tokens
                record(
                    "update",
                    client=index,
                    step=step,
                    **summarize(groups),
                    output_tokens=tokens,
                    publication_seconds=published - start,
                    sampling_seconds=sampled - published,
                    forward_backward_seconds=forwarded - sampled,
                    optimizer_seconds=done - forwarded,
                    iteration_seconds=done - start,
                    forward_metrics=forward.metrics,
                    optimizer_metrics=metrics,
                )
            start = time.monotonic()
            sampler = publish("final")
            published = time.monotonic()
            probe = sampler.sample(
                types.ModelInput.from_ints(problems[index][0][0]),
                1,
                types.SamplingParams(max_tokens=8, temperature=0),
            ).result()
            if not probe.sequences or not probe.sequences[0].tokens:
                raise ValueError(f"Client {index} final sampler returned no tokens")
            result = {
                "client": index,
                "updates": config.updates,
                "publications": len(paths),
                "output_tokens": total_tokens,
                "nonzero_gradient_updates": nonzero_updates,
                "elapsed_seconds": time.monotonic() - started,
                "final_publication_seconds": published - start,
                "final_probe_seconds": time.monotonic() - published,
            }
            record("client_complete", **result)
            return result
        except BaseException:
            failed.set()
            record("client_failed", client=index)
            raise

    started = time.monotonic()
    with ThreadPoolExecutor(args.clients) as pool:
        futures = [pool.submit(run_client, index) for index in range(args.clients)]
        results = [future.result() for future in as_completed(futures)]
    record(
        "completed",
        clients=args.clients,
        updates=sum(int(row["updates"]) for row in results),
        publications=sum(int(row["publications"]) for row in results),
        output_tokens=sum(int(row["output_tokens"]) for row in results),
        seconds=time.monotonic() - started,
    )


if __name__ == "__main__":
    main()
