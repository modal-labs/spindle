import pytest

from spindle.backends.loom_config import LoomBackendConfig
from spindle.configs.deepseek_v41_flash_1214_lora_128k_loom import (
    Config as DeepSeekLoom,
)
from spindle.configs.qwen35_4b_lora_32k_loom import Config as Qwen35Loom
from spindle.configuration import BaseConfig
from spindle.deployments import DeploymentConfig, config_path, load


@pytest.mark.parametrize(
    "name,context,cp,tp,rank,checkpointing",
    [
        ("qwen4-35b-a3b-lora-64k-loom", 65536, 2, 1, 64, "preact_mxfp8"),
        ("qwen4-35b-a3b-lora-256k-loom", 262144, 2, 1, 64, "layer"),
        ("deepseek-v41-flash-1214-lora-128k-loom", 131072, 4, 4, 32, "layer"),
        ("deepseek-v41-flash-1214-lora-256k-loom", 262144, 8, 4, 32, "layer"),
        ("inkling2-small-lora-128k-loom", 131072, 8, 4, 32, "preact_mxfp8"),
    ],
)
def test_long_context_loom_deployments(
    name: str, context: int, cp: int, tp: int, rank: int, checkpointing: str
) -> None:
    deployment = DeploymentConfig.create(load(config_path(name)))
    trainer = deployment.trainer_settings["loom"]
    sampler = deployment.inference_settings
    assert trainer["cp"] == trainer["ep"] == cp
    assert trainer["fsdp"] == 1
    assert trainer["max_context_length"] == sampler["context_length"] == context
    assert trainer["max_lora_rank"] == sampler["max_lora_rank"] == rank
    assert trainer["activation_checkpointing"] == checkpointing
    assert sampler["tp_size"] == tp
    assert (
        trainer["num_adapters"]
        == deployment.recipe.sampler_persistence_concurrency
        == 4
    )
    if name.startswith("qwen4"):
        assert sampler["experts_shared_outer_loras"]
        assert "in_proj_qkvz" in sampler["lora_target_modules"]
    else:
        assert not sampler.get("experts_shared_outer_loras")
        assert "moe_runner_backend" not in sampler
        assert sampler["ep_size"] == tp
        assert sampler["enable_hierarchical_cache"]
    if name.startswith("inkling2"):
        # The pinned image lacks the Inkling-specific DeepGEMM build.
        assert sampler.get("moe_a2a_backend") != "megamoe"
        assert sampler["lora_backend"] == "triton"


@pytest.mark.parametrize("mode", ["preact_bf16", "layer_offload"])
def test_loom_checkpointing_override(mode: str) -> None:
    recipe = Qwen35Loom(overrides={"loom_cfg.activation_checkpointing": mode})
    deployment = DeploymentConfig.create(recipe)
    assert deployment.trainer_settings["loom"]["activation_checkpointing"] == mode


def test_context_parallelism_does_not_enable_expert_parallelism() -> None:
    recipe = load(config_path("gpt-oss-20b-lora-32k-loom"))
    recipe.loom_cfg = {"cp": 2}
    trainer = DeploymentConfig.create(recipe).trainer_settings["loom"]
    assert trainer["cp"] == 2
    assert trainer["ep"] == 1


def test_fsdp_is_opt_in_and_only_changes_the_trainer() -> None:
    default = DeploymentConfig.create(Qwen35Loom(loom_cfg={"cp": 2}))
    sharded = DeploymentConfig.create(Qwen35Loom())
    assert default.trainer_settings["loom"]["cp"] == 2
    assert default.trainer_settings["loom"]["fsdp"] == 1
    assert sharded.trainer_settings["loom"]["fsdp"] == 2
    assert sharded.trainer_revision() != default.trainer_revision()
    assert sharded.inference_identity() == default.inference_identity()


def test_loom_allows_parallel_sampler_persistence_and_sampling_stability() -> None:
    configured = DeploymentConfig.create(
        Qwen35Loom(
            overrides={
                "sampler_persistence_concurrency": 4,
                "stability_info.sampling_mask": "allowed",
                "stability_info.sampling_probabilities": "allowed",
            }
        )
    )
    assert configured.recipe.sampler_persistence_concurrency == 4
    assert configured.recipe.stability_info["sampling_mask"] == "allowed"
    assert configured.recipe.stability_info["sampling_probabilities"] == "allowed"


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"model": "example:custom_model"}, "Unsupported Loom checkpoint"),
        ({"weights_revision": "main"}, "weights_revision"),
        ({"parameterization": "full"}, "lora parameterization"),
        (
            {"checkpoint_persistence_concurrency": 2},
            "checkpoint_persistence_concurrency",
        ),
        ({"stability_info.routed_experts": "allowed"}, "routed_experts"),
        ({"trainer_gpus_per_node": 4, "loom_cfg.cp": 2}, "cp must be"),
        ({"loom_cfg.dp": 2}, "managed"),
        ({"loom_cfg.preset": "qwen3.5-text"}, "managed"),
        ({"loom_cfg.activation_checkpointing": "off"}, "activation_checkpointing"),
        ({"loom_cfg.cp": 1}, "requires cp=ep=fsdp=1"),
        ({"loom_cfg.ep": 2}, "experts"),
        ({"loom_cfg.fsdp": 3}, "must divide"),
        ({"loom_cfg.microbatch_tokens": 16384}, "microbatch_tokens"),
        ({"loom_cfg.microbatch_tokens": 32769}, "multiple of 4"),
    ],
)
def test_loom_rejects_invalid_layout_before_launch(
    overrides: dict[str, object], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        DeploymentConfig.create(Qwen35Loom(overrides=overrides))


def gb200_deepseek(**overrides: object) -> BaseConfig:
    settings = {
        "trainer_gpu": "GB200",
        "trainer_gpus_per_node": 4,
        "trainer_nodes": 4,
        "trainer_image": "loom-v0.3.4-arm64",
        "loom_cfg": {"cp": 16, "ep": 16},
        **overrides,
    }
    return DeepSeekLoom(**settings)


@pytest.mark.parametrize(
    "loom_cfg,layout",
    [
        ({}, (16, 1, 1, 1)),
        ({"cp": 16}, (1, 16, 1, 1)),
        ({"cp": 16, "ep": 4, "fsdp": 16}, (1, 16, 4, 16)),
        ({"cp": 16, "ep": 16}, (1, 16, 16, 1)),
    ],
)
def test_multi_node_layout_covers_every_rank_torchrun_starts(
    loom_cfg: dict[str, int], layout: tuple[int, int, int, int]
) -> None:
    recipe = gb200_deepseek(loom_cfg=loom_cfg)
    deployment = DeploymentConfig.create(recipe)
    trainer = LoomBackendConfig.model_validate(deployment.trainer_settings["loom"])
    assert trainer == LoomBackendConfig.from_recipe(recipe, deployment.asset_path)
    assert (trainer.dp, trainer.cp, trainer.ep, trainer.fsdp) == layout
    # The executor asks Loom for dp * cp ranks and compares that with WORLD_SIZE.
    assert trainer.dp * trainer.cp == recipe.trainer_nodes * 4


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"trainer_nodes": 0}, "trainer_nodes must be positive"),
        ({"trainer_gpu": "B300"}, "require trainer_gpu GB200"),
        ({"trainer_gpu": ["GB200", "B300"]}, "cannot mix GB200"),
        ({"trainer_gpus_per_node": 2}, "trainer_gpus_per_node=4"),
        ({"trainer_nodes": 19}, "at most 18 nodes"),
        ({"loom_cfg": {"cp": 4, "ep": 4}}, r"total trainer GPU count \(16\)"),
        ({"loom_cfg": {"cp": 16, "ep": 3}}, "must divide the total"),
        (
            {
                "trainer_nodes": 3,
                "loom_cfg": {"cp": 12, "ep": 6, "microbatch_tokens": 131088},
            },
            "4 GPUs on each host",
        ),
    ],
)
def test_multi_node_rejects_layouts_that_fail_at_startup(
    overrides: dict[str, object], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        DeploymentConfig.create(gb200_deepseek(**overrides))


def test_qwen35_08b_loom_deployment() -> None:
    deployment = DeploymentConfig.create(load(config_path("qwen35-0-8b-lora-32k-loom")))
    trainer = deployment.trainer_settings["loom"]
    assert trainer["preset"] == "qwen3.5-0.8b"
    assert deployment.recipe.trainer_gpu == "B300"
    assert trainer["dp"] == 2
    assert trainer["cp"] == trainer["ep"] == trainer["fsdp"] == 1
    assert trainer["num_adapters"] == 8
    assert trainer["microbatch_tokens"] == 32768
    assert (
        trainer["max_context_length"]
        == deployment.inference_settings["context_length"]
        == 32768
    )
    assert deployment.recipe.sampler_persistence_concurrency == 8


def test_custom_qwen35_text_pins_both_workers() -> None:
    recipe = load(config_path("qwen35-0-8b-lora-32k-loom"))
    recipe.model = "example/custom-text"
    with pytest.raises(ValueError, match="weights_revision"):
        DeploymentConfig.create(recipe)
    recipe.weights_revision = "a" * 40
    deployment = DeploymentConfig.create(recipe)
    trainer = deployment.trainer_settings["loom"]
    assert trainer["preset"] == "qwen3.5-text"
    assert trainer["hf_checkpoint"] == deployment.asset_path
    assert deployment.asset_path.endswith(f"/{recipe.model}/{recipe.weights_revision}")
    assert trainer["dp"] == 2 and trainer["cp"] == 1
    assert "lm_head" in deployment.inference_settings["lora_target_modules"]
