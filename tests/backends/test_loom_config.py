from __future__ import annotations

import pytest
from tinker import LoraConfig

from spindle.backends.loom_config import LoomBackendConfig, check_lora_request
from spindle.configs.qwen35_4b_lora_32k_loom import Config as Qwen35Loom
from spindle.configuration import BaseConfig
from spindle.deployments import DeploymentConfig, config_path, load, validate_frontend


@pytest.mark.parametrize(
    ("model", "preset", "expert_weights", "ep"),
    [
        ("gpt-oss-20b", "gpt-oss-20b", "mxfp4", 2),
        ("gpt-oss-120b", "gpt-oss-120b", "mxfp4", 2),
        ("qwen3-4b", "qwen3-4b", None, 1),
        ("qwen3-8b", "qwen3-8b", None, 1),
        ("qwen35-4b", "qwen3.5-4b", None, 1),
        ("qwen35-9b-instruct", "qwen3.5-9b", None, 1),
        ("qwen35-35b-a3b", "qwen3.5-35b-a3b", None, 2),
    ],
)
def test_released_loom_model_settings(
    model: str, preset: str, expert_weights: str | None, ep: int
) -> None:
    recipe = load(config_path(f"{model}-lora-32k-loom"))
    original = DeploymentConfig.create(recipe)
    deployment = DeploymentConfig.model_validate_json(original.model_dump_json())
    trainer = LoomBackendConfig(**deployment.trainer_settings["loom"])
    sampler = deployment.inference_settings
    assert trainer.preset == preset
    assert trainer.expert_weights == expert_weights
    assert trainer.weights_revision == deployment.recipe.weights_revision
    assert trainer.weights_revision in deployment.asset_path
    assert deployment.asset_path == trainer.hf_checkpoint
    assert trainer.cp == recipe.trainer_gpus_per_node
    assert trainer.ep == ep
    assert trainer.num_adapters == recipe.trainer_max_clients_per_instance
    assert trainer.max_lora_rank == sampler["max_lora_rank"]
    assert trainer.has_experts == sampler.get("experts_shared_outer_loras", False)
    assert deployment.trainer_revision() == original.trainer_revision()


@pytest.mark.parametrize(
    ("model", "lora_backend", "moe_runner"),
    [
        ("openai/gpt-oss-20b", "triton", "marlin"),
        ("Qwen/Qwen3.5-4B", "triton_v2", None),
        ("Qwen/Qwen3.5-35B-A3B", "triton_v2", "lora_triton"),
    ],
)
def test_custom_loom_recipe_defaults(
    model: str, lora_backend: str, moe_runner: str | None
) -> None:
    deployment = DeploymentConfig.create(BaseConfig(backend="loom", model=model))
    assert deployment.recipe.sampler_persistence_concurrency == 1
    assert deployment.recipe.inference_image == "sglang-v0.5.23-6ce41f3"
    assert deployment.inference_settings["lora_backend"] == lora_backend
    assert deployment.inference_settings.get("moe_runner_backend") == moe_runner
    assert BaseConfig().sampler_persistence_concurrency == 8


def test_loom_changes_track_trainer_and_sampler_dependencies() -> None:
    recipe = load(config_path("qwen35-4b-lora-32k-loom"))
    loom = DeploymentConfig.create(recipe)
    other = DeploymentConfig.create(load(config_path("qwen35-4b-lora-32k")))
    validate_frontend([loom.recipe, other.recipe])
    assert loom.weights_repo == other.weights_repo
    assert loom.asset_path != other.asset_path
    recipe.loom_cfg["microbatch_tokens"] = 65536
    larger = DeploymentConfig.create(recipe)
    assert larger.trainer_revision() != loom.trainer_revision()
    assert larger.inference_identity() == loom.inference_identity()
    recipe.loom_cfg["max_lora_rank"] = 8
    smaller = DeploymentConfig.create(recipe)
    assert smaller.inference_settings["max_lora_rank"] == 8
    assert smaller.inference_identity() != loom.inference_identity()


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"model": "example:custom_model"}, "Unsupported Loom checkpoint"),
        ({"weights_revision": "main"}, "weights_revision"),
        ({"trainer_nodes": 2}, "single-node"),
        ({"parameterization": "full"}, "lora parameterization"),
        (
            {"checkpoint_persistence_concurrency": 2},
            "checkpoint_persistence_concurrency",
        ),
        ({"sampler_persistence_concurrency": 2}, "sampler_persistence_concurrency"),
        ({"stability_info.sampling_mask": "default"}, "stability capture"),
        ({"loom_cfg.num_adapters": 1}, "managed"),
        ({"loom_cfg.cp": 1}, "managed"),
        ({"loom_cfg.ep": 2}, "experts"),
        ({"loom_cfg.fsdp": 3}, "must divide"),
        ({"loom_cfg.microbatch_tokens": 16384}, "microbatch_tokens"),
        ({"loom_cfg.microbatch_tokens": 32769}, "multiple of 4"),
        ({"loom_cfg.head_chunk_size": 0}, "head_chunk_size"),
        ({"loom_cfg.max_lora_rank": True}, "max_lora_rank"),
        ({"loom_cfg.bad_argument": 1}, "bad_argument"),
        ({"max_context_length": 262145}, "at most 262144"),
    ],
)
def test_loom_rejects_invalid_layout_before_launch(
    overrides: dict[str, object], error: str
) -> None:
    recipe = Qwen35Loom(overrides=overrides)
    with pytest.raises(ValueError, match=error):
        DeploymentConfig.create(recipe)


@pytest.mark.parametrize(
    ("lora", "error"),
    [
        (LoraConfig(rank=0), "rank"),
        (LoraConfig(rank=33), "rank"),
        (
            LoraConfig(rank=4, train_attn=False, train_mlp=False, train_unembed=False),
            "at least one",
        ),
        (LoraConfig(rank=4, seed=-(2**63) - 1), "seed"),
        (LoraConfig(rank=4, seed=2**64), "seed"),
    ],
)
def test_invalid_loom_adapter(lora: LoraConfig, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_lora_request(lora, 32)


@pytest.mark.parametrize("seed", [None, -(2**63), 2**64 - 1])
def test_loom_allows_attention_only_and_full_seed_range(seed: int | None) -> None:
    check_lora_request(
        LoraConfig(rank=32, seed=seed, train_mlp=False, train_unembed=False), 32
    )
