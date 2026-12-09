"""GRPO on DAPO-Math through the stock Tinker SDK. See reference_runs/README.md."""

import argparse
import dataclasses
import importlib.metadata
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import cast

import numpy as np
import tinker
from huggingface_hub import hf_hub_download
from tinker import types
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast


@dataclasses.dataclass(frozen=True)
class Config:
    model: str
    tokenizer_revision: str
    enable_thinking: bool = False
    dataset: str = "zhuzilin/dapo-math-17k"
    dataset_revision: str = "2e65612930298bde4c5d58fd97b3f23a483aaff9"
    seed: int = 1234
    max_response_tokens: int = 2048
    temperature: float = 1.0
    updates: int = 20
    groups: int = 32
    samples_per_group: int = 8
    eval_problems: int = 128
    eval_samples: int = 2
    evaluation_interval: int = 5
    checkpoint_interval: int = 10
    lora_rank: int = 32
    loss: types.LossFnType = "importance_sampling"
    learning_rate: float = 4e-5


Problem = tuple[list[int], str]
Group = tuple[list[int], list[types.SampledSequence], list[float]]


def sample(
    sampler: tinker.SamplingClient,
    problems: list[Problem],
    count: int,
    config: Config,
    tokenizer: PreTrainedTokenizerBase,
) -> list[Group]:
    """Graded responses to each problem. Requests run concurrently."""
    params = types.SamplingParams(
        max_tokens=config.max_response_tokens,
        temperature=config.temperature,
        seed=config.seed,
        stop=[tokenizer.eos_token_id],
    )

    def one(problem: Problem) -> Group:
        prompt, label = problem
        model_input = types.ModelInput.from_ints(prompt)
        sequences = sampler.sample(model_input, count, params).result().sequences
        answers = [
            re.findall(r"\\boxed\{([^{}]*)\}", tokenizer.decode(s.tokens))
            for s in sequences
        ]
        return prompt, sequences, [float(a[-1:] == [label]) for a in answers]

    with ThreadPoolExecutor(len(problems)) as pool:
        return list(pool.map(one, problems))


def summarize(groups: list[Group]) -> dict[str, float]:
    sequences = [s for _, sequences, _ in groups for s in sequences]
    return {
        "responses": len(sequences),
        "reward": mean(r for _, _, rewards in groups for r in rewards),
        "response_tokens_mean": mean(len(s.tokens) for s in sequences),
        "truncated_fraction": mean(s.stop_reason == "length" for s in sequences),
    }


def datum(
    prompt: list[int], sequence: types.SampledSequence, advantage: float
) -> types.Datum:
    tokens = prompt + list(sequence.tokens)
    prefix = [0.0] * (len(prompt) - 1)
    floats = {
        "logprobs": prefix + list(sequence.logprobs or []),
        "advantages": prefix + [advantage] * len(sequence.tokens),
    }
    size = [len(tokens) - 1]
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(
                data=tokens[1:], dtype="int64", shape=size
            ),
            **{
                name: types.TensorData(data=values, dtype="float32", shape=size)
                for name, values in floats.items()
            },
        },
    )


def validate_restore(
    service: tinker.ServiceClient,
    training: tinker.TrainingClient,
    checkpoint: str,
    batch: list[types.Datum],
    config: Config,
    adam: types.AdamParams,
    prompt: list[int],
) -> dict[str, float | int]:
    """Replay an Adam momentum step, then return to the measured checkpoint."""
    if not batch:
        raise ValueError("Restore validation needs a sampled batch")
    batch = [
        types.Datum(
            model_input=row.model_input,
            loss_fn_inputs={
                **row.loss_fn_inputs,
                "advantages": types.TensorData(
                    data=[float(p != 0) for p in row.loss_fn_inputs["logprobs"].data],
                    dtype="float32",
                    shape=row.loss_fn_inputs["logprobs"].shape,
                ),
            },
        )
        for row in batch
    ]

    def scores() -> np.ndarray:
        result = training.forward(batch, config.loss).result()
        values = np.concatenate(
            [np.asarray(row["logprobs"].data) for row in result.loss_fn_outputs]
        )
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Restore validation returned empty or nonfinite scores")
        return values

    def update(data: list[types.Datum], *, momentum_only: bool = False) -> None:
        training.forward_backward(data, config.loss).result()
        metrics = training.optim_step(adam).result().metrics or {}
        if metrics.get("update_successful:mean", 1.0) != 1.0:
            raise ValueError(f"Restore validation update was rejected: {metrics}")
        norm = metrics.get("grad_norm:mean")
        if momentum_only and norm is not None and norm != 0:
            raise ValueError(
                f"Restore validation momentum step has nonzero gradients: {norm}"
            )

    measured = scores()
    update(batch)
    probe_checkpoint = training.save_state("restore-probe").result().path
    zero_gradients = [
        types.Datum(
            model_input=row.model_input,
            loss_fn_inputs={
                **row.loss_fn_inputs,
                "advantages": types.TensorData(
                    data=[0.0] * len(row.loss_fn_inputs["advantages"].data),
                    dtype="float32",
                    shape=row.loss_fn_inputs["advantages"].shape,
                ),
            },
        )
        for row in batch
    ]
    before = scores()
    update(zero_gradients, momentum_only=True)
    expected = scores()
    training.save_state("restore-expected").result()
    training.load_state_with_optimizer(probe_checkpoint).result()
    restored = scores()
    np.testing.assert_allclose(restored, before, rtol=2e-4, atol=2e-4)
    update(zero_gradients, momentum_only=True)
    replayed = scores()
    np.testing.assert_allclose(replayed, expected, rtol=2e-4, atol=2e-4)
    change = float(np.max(np.abs(expected - before)))
    if change == 0:
        raise ValueError("Restore validation momentum step did not change probe scores")
    training.save_state("restore-replayed").result()
    training.load_state_with_optimizer(checkpoint).result()
    measured_restored = scores()
    np.testing.assert_allclose(measured_restored, measured, rtol=2e-4, atol=2e-4)
    path = training.save_weights_for_sampler("restored-final").result().path
    sampler = service.create_sampling_client(model_path=path)
    sampled = sampler.sample(
        types.ModelInput.from_ints(prompt),
        1,
        types.SamplingParams(max_tokens=16, temperature=0, seed=config.seed),
    ).result()
    if not sampled.sequences or not sampled.sequences[0].tokens:
        raise ValueError("Restored sampler returned no tokens")
    return {
        "measured_restore_max_abs_error": float(
            np.max(np.abs(measured_restored - measured))
        ),
        "restore_max_abs_error": float(np.max(np.abs(restored - before))),
        "replay_max_abs_error": float(np.max(np.abs(replayed - expected))),
        "update_max_abs_change": change,
        "probe_tokens": int(before.size),
        "sampled_tokens": len(sampled.sequences[0].tokens),
        "rtol": 2e-4,
        "atol": 2e-4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--base-model", required=True, help="model ID or deployment name"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new JSONL output file"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="use two updates and four groups"
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        nargs=2,
        metavar=("MODEL", "REVISION"),
        help="pinned tokenizer",
    )
    parser.add_argument("--trust-tokenizer-code", action="store_true")
    args = parser.parse_args()
    config = Config(model=args.tokenizer[0], tokenizer_revision=args.tokenizer[1])
    if args.smoke:
        config = dataclasses.replace(
            config, updates=2, groups=4, eval_problems=8, evaluation_interval=1
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)

    def record(event: str, **fields: object) -> None:
        with args.output.open("a") as stream:
            line = {"time": time.time(), "event": event, **fields}
            stream.write(json.dumps(line, allow_nan=False) + "\n")

    tokenizer = cast(
        PreTrainedTokenizerBase,
        (
            AutoTokenizer.from_pretrained(
                config.model, revision=config.tokenizer_revision, trust_remote_code=True
            )
            if args.trust_tokenizer_code
            else PreTrainedTokenizerFast.from_pretrained(
                config.model, revision=config.tokenizer_revision
            )
        ),
    )
    dataset = hf_hub_download(
        config.dataset,
        config.dataset.split("/")[-1] + ".jsonl",
        repo_type="dataset",
        revision=config.dataset_revision,
    )
    rows = [json.loads(line) for line in Path(dataset).read_text().splitlines()]
    count = config.eval_problems + config.updates * config.groups
    problems: list[Problem] = [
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
        for row in random.Random(config.seed).sample(rows, count)
    ]
    held_out = problems[: config.eval_problems]
    service = tinker.ServiceClient()
    training = service.create_lora_training_client(args.base_model, config.lora_rank)
    adam = types.AdamParams(learning_rate=config.learning_rate)
    record(
        "run",
        config=dataclasses.asdict(config),
        adam=adam.model_dump(),
        tinker_sdk=importlib.metadata.version("tinker"),
        recipe=args.base_model,
    )
    clock, previous = time.monotonic, None
    restore_batch: list[types.Datum] = []
    for step in range(config.updates + 1):
        start = clock()
        path = training.save_weights_for_sampler(f"step-{step}").result().path
        sampler = service.create_sampling_client(model_path=path)
        record("publication", step=step, seconds=clock() - start)
        last = step == config.updates
        if last or step % config.evaluation_interval == 0:
            start = clock()
            evaluated = sample(
                sampler, held_out, config.eval_samples, config, tokenizer
            )
            record(
                "evaluation", step=step, **summarize(evaluated), seconds=clock() - start
            )
        if last or step % config.checkpoint_interval == 0:
            start = clock()
            checkpoint = training.save_state(f"step-{step}").result().path
            record("checkpoint", step=step, seconds=clock() - start)
            if last:
                start = clock()
                restored = validate_restore(
                    service,
                    training,
                    checkpoint,
                    restore_batch,
                    config,
                    adam,
                    held_out[0][0],
                )
                record(
                    "restore_validation",
                    step=step,
                    method="momentum_replay",
                    **restored,
                    seconds=clock() - start,
                )
        if last:
            break
        start = clock()
        first = config.eval_problems + step * config.groups
        batch = problems[first : first + config.groups]
        sampled = sample(sampler, batch, config.samples_per_group, config, tokenizer)
        sampling_done = clock()
        datums = [
            datum(prompt, sequence, reward - mean(rewards))
            for prompt, sequences, rewards in sampled
            for sequence, reward in zip(sequences, rewards)
        ]
        restore_batch = datums[:8]
        forward = training.forward_backward(datums, config.loss).result()
        forward_done = clock()
        optimizer = training.optim_step(adam).result()
        metrics = optimizer.metrics or {}
        if metrics.get("update_successful:mean", 1.0) != 1.0:
            raise SystemExit(f"Update {step + 1} was rejected: {metrics}")
        timing = {
            "sampling_seconds": sampling_done - start,
            "forward_backward_seconds": forward_done - sampling_done,
            "optimizer_seconds": clock() - forward_done,
        }
        if previous:
            timing["seconds_since_previous_update"] = clock() - previous
        previous = clock()
        record(
            "update",
            step=step + 1,
            **summarize(sampled),
            **timing,
            forward_metrics=forward.metrics,
            optimizer_metrics=metrics,
        )


if __name__ == "__main__":
    main()
