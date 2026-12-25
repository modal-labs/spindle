import pytest
from tinker import LoraConfig

from spindle.backends.loom_config import GLM54, resolve_lora_request
from spindle.configs.glm54_lora_256k_loom import Config as Glm54Loom
from spindle.configs.qwen35_4b_lora_32k_loom import Config as Qwen35Loom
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
        ({"trainer_nodes": 2}, "single-node"),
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


def test_glm54_loom_deployment_targets_shared_outer_strict_loading() -> None:
    recipe = Glm54Loom()
    deployment = DeploymentConfig.create(recipe)
    trainer = deployment.trainer_settings["loom"]
    sampler = deployment.inference_settings
    assert trainer["preset"] == GLM54
    assert trainer["max_context_length"] == sampler["context_length"] == 262144
    assert trainer["microbatch_tokens"] == 262144
    assert trainer["max_lora_rank"] == sampler["max_lora_rank"] == 64
    assert trainer["num_adapters"] == 8
    assert deployment.recipe.sampler_persistence_concurrency == 1
    assert trainer["head_chunk_size"] == 4096
    assert trainer["offload_optimizer_state"] == 1.0
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        threads = int(deployment.recipe.trainer_env[key])
        assert 0 < threads * recipe.trainer_gpus_per_node <= recipe.trainer_cpu
    assert trainer["weights_revision"] == "e123c583d8cea643b7fec941d9b4b925a4ca4c2b"
    assert trainer["ep"] == 8 and trainer["cp"] == 8 and trainer["fsdp"] == 8
    assert sampler["experts_shared_outer_loras"] is True
    assert sampler["lora_strict_loading"] is True
    assert sampler["weight_loader_disable_mmap"] is False
    assert sampler["enable_deterministic_inference"] is True
    assert "mxfp8_gemm" in sampler["flashinfer_autotune_skip_ops"]
    assert sampler["moe_runner_backend"] == "lora_cutedsl"
    assert sampler["lora_backend"] == "triton_v2"
    assert sampler["max_loras_per_batch"] >= trainer["num_adapters"] + 1
    assert sampler["lora_target_modules"] == [
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def test_glm54_keeps_the_output_head_frozen_with_client_defaults() -> None:
    requested = LoraConfig(rank=16, seed=42)
    effective = resolve_lora_request(requested, 32, GLM54)
    assert effective == LoraConfig(rank=16, seed=42, train_unembed=False)
    assert requested.train_unembed
    with pytest.raises(ValueError, match="keeps the output head frozen"):
        resolve_lora_request(
            LoraConfig(rank=16, train_attn=False, train_mlp=False), 32, GLM54
        )


def test_glm54_configures_each_worker_independently() -> None:
    recipe = Glm54Loom(overrides={"loom_cfg.ep": 4})
    deployment = DeploymentConfig.create(recipe)
    assert deployment.trainer_settings["loom"]["ep"] == 4
    assert deployment.inference_settings["ep_size"] == 8


@pytest.mark.parametrize("offload", [-0.1, 1.1, float("nan")])
def test_loom_rejects_invalid_optimizer_offload(offload: float) -> None:
    with pytest.raises(ValueError, match="offload_optimizer_state"):
        DeploymentConfig.create(
            Glm54Loom(overrides={"loom_cfg.offload_optimizer_state": offload})
        )
