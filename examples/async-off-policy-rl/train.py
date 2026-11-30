import asyncio
from typing import Literal

import chz
from tinker_cookbook.recipes.code_rl.code_env import DeepcoderDatasetBuilder
from tinker_cookbook.rl.train import AsyncConfig, Config, StreamMinibatchConfig, main
from tinker_cookbook.sandbox import SandboxBackend


@chz.chz
class CLIConfig:
    base_url: str
    log_path: str
    mode: Literal["sync", "stream", "async"] = "async"
    sampling_steps_ahead: int = 1
    model_name: str = "Qwen/Qwen3.5-9B"
    renderer_name: str = "qwen3_5_disable_thinking"
    group_size: int = 8
    groups_per_batch: int = 16
    max_tokens: int = 4096
    learning_rate: float = 2e-5
    lora_rank: int = 32
    max_steps: int = 25
    seed: int = 0
    wandb_project: str | None = None
    wandb_name: str | None = None


def build_config(cli: CLIConfig) -> Config:
    loss_fn = "ppo"
    return Config(
        base_url=cli.base_url,
        model_name=cli.model_name,
        renderer_name=cli.renderer_name,
        recipe_name="spindle_async_off_policy_rl",
        lora_rank=cli.lora_rank,
        learning_rate=cli.learning_rate,
        max_tokens=cli.max_tokens,
        max_steps=cli.max_steps,
        loss_fn=loss_fn,
        dataset_builder=DeepcoderDatasetBuilder(
            model_name_for_tokenizer=cli.model_name,
            renderer_name=cli.renderer_name,
            batch_size=cli.groups_per_batch,
            group_size=cli.group_size,
            seed=cli.seed,
            sandbox_backend=SandboxBackend.MODAL,
            max_generation_tokens=cli.max_tokens,
        ),
        async_config=AsyncConfig(
            groups_per_batch=cli.groups_per_batch,
            sampling_steps_ahead=cli.sampling_steps_ahead,
            loss_fn=loss_fn,
            inflight_weight_updates=False,
        )
        if cli.mode == "async"
        else None,
        stream_minibatch_config=StreamMinibatchConfig(
            groups_per_batch=cli.groups_per_batch, num_minibatches=4
        )
        if cli.mode == "stream"
        else None,
        eval_every=0,
        save_every=0,
        log_path=cli.log_path,
        wandb_project=cli.wandb_project,
        wandb_name=cli.wandb_name,
    )


if __name__ == "__main__":
    asyncio.run(main(build_config(chz.entrypoint(CLIConfig))))
