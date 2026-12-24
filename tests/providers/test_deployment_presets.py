import json

import pytest

from spindle.backends.deployment import backend_config, serving_options
from spindle.backends.miles_config import GDN_INPUT_PROJECTIONS
from spindle.control_plane.deployments import FrontendSettings
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.providers.modal.deployment_configs import (
    FRONTEND_SETTINGS_ENV,
    frontend_settings_from_env,
)


@pytest.mark.parametrize(
    "path",
    sorted(config_path("qwen35-9b-lora-16k").parent.glob("[!_]*.py")),
    ids=lambda p: p.stem,
)
def test_all_packaged_recipes_validate_offline(path):
    spec = load(path)
    config = backend_config(spec)
    assert config[spec.backend]["hf_checkpoint"] == "/assets/pending"
    serving_options(spec)
    if spec.parameterization == "lora":
        resolved = DeploymentConfig.create(spec)
        if resolved.recipe.inference_lora_routing == "cache_wait":
            assert resolved.inference_settings["max_running_requests"] > 0
            assert resolved.inference_settings["max_queued_requests"] > 0
        if spec.backend == "loom":
            trainer = resolved.trainer_settings["loom"]
            assert trainer["weights_revision"] in resolved.asset_path
            assert (
                trainer["max_lora_rank"] == resolved.inference_settings["max_lora_rank"]
            )
            if spec.model in {
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "thinkingmachines/Inkling-2-Small",
            }:
                previous = (
                    "inkling2-small-lora-64k"
                    if spec.model == "thinkingmachines/Inkling-2-Small"
                    else "deepseek-v41-flash-1214-lora-64k"
                )
                existing = DeploymentConfig.create(load(config_path(previous)))
                assert (
                    resolved.inference_settings["lora_target_modules"]
                    == existing.inference_settings["lora_target_modules"]
                )
                return
            if spec.model == "zai-org/GLM-5.4":
                assert (trainer["cp"], trainer["ep"], trainer["fsdp"]) == (8, 8, 8)
                assert set(resolved.inference_settings["lora_target_modules"]) == {
                    "q_a_proj",
                    "q_b_proj",
                    "kv_a_proj_with_mqa",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                }
                return
            expected = {"q_proj", "k_proj", "v_proj", "o_proj", "down_proj", "lm_head"}
            if spec.model.startswith("openai/gpt-oss-"):
                assert (trainer["cp"], trainer["ep"], trainer["fsdp"]) == (2, 2, 1)
                expected.add("gate_up_proj")
            else:
                assert trainer["fsdp"] == (
                    2
                    if spec.model.startswith("Qwen/Qwen3") and trainer["cp"] == 2
                    else 1
                )
                expected.update(("gate_proj", "up_proj"))
            if spec.model.startswith(("Qwen/Qwen3.5-", "Qwen/Qwen4-")):
                expected.update(("in_proj_qkvz", "in_proj_ba", "out_proj"))
            assert expected == set(resolved.inference_settings["lora_target_modules"])
            return
        # Legacy Megatron selectors also match vision layers in current Bridge.
        # Samplers match the path after a wildcard as a module-name suffix, and
        # serve the Qwen3.5 linear-attention input projections fused.
        expected = {
            target
            if spec.miles_cfg.get("model_type") == "inkling2"
            else target.rsplit("*.", 1)[-1]
            for target in spec.miles_cfg["target_modules"]
        }
        if expected & set(GDN_INPUT_PROJECTIONS):
            expected = expected - set(GDN_INPUT_PROJECTIONS)
            expected |= {"in_proj_qkvz", "in_proj_ba"}
        if spec.miles_cfg.get("model_type") == "inkling2-mini":
            expected = {"qkvr", "wo_ud", "lm_head"}
        if "model.llm.unembed" in expected:
            expected.remove("model.llm.unembed")
            expected.add("lm_head")
        assert expected == set(resolved.inference_settings["lora_target_modules"])


@pytest.mark.parametrize(
    "preset,algorithm,draft",
    [
        ("qwen3-8b-lora-32k", "DFLASH", "z-lab/Qwen3-8B-DFlash-b16"),
        ("qwen35-9b-instruct-lora-16k", "DFLASH", "modal-labs/Qwen3.5-9B-DFlash"),
        ("qwen35-9b-instruct-lora-32k", "DFLASH", "modal-labs/Qwen3.5-9B-DFlash"),
        ("qwen38-27b-lora-32k", "DFLASH", "incoai/Qwen3.8-27B-DFlash2"),
        ("glm53-flash-lora-32k", "DFLASH", "modal-labs/GLM-5.3-Flash-DFlash"),
        ("qwen35-4b-lora-32k", "NEXTN", ""),
        ("qwen3-4b-lora-32k", None, ""),
        ("qwen25-7b-instruct-lora-32k", None, ""),
        ("qwen25-3b-lora-32k", None, ""),
        ("qwen35-2b-lora-32k", None, ""),
    ],
)
def test_speculative_defaults_use_model_specific_drafts(preset, algorithm, draft):
    spec = load(config_path(preset))
    deployment = DeploymentConfig.create(spec)
    assert spec.inference_draft_model == draft
    serving = deployment.inference_settings
    assert serving.get("speculative_algorithm") == algorithm
    if draft:
        assert serving["speculative_draft_model_path"] == deployment.draft_asset_path
    elif algorithm == "NEXTN":
        assert serving["speculative_draft_model_path"] == deployment.asset_path
    else:
        assert "speculative_draft_model_path" not in serving
        assert spec.inference_gpu == "H100"


@pytest.mark.parametrize("preset", ["qwen35-35b-a3b-fft-64k", "qwen36-35b-a3b-fft-64k"])
def test_moe_recipes_preserve_trainer_expert_parallelism(preset):
    config = backend_config(load(config_path(preset)))["megatron"]
    assert config["expert_model_parallel_size"] == 8
    assert config["provider_overrides"]["moe_token_dispatcher_type"] == "alltoall"


def test_moe_rollout_preserves_attention_data_parallelism():
    spec = load(config_path("qwen35-35b-a3b-fft-64k"))
    options = serving_options(spec)
    assert options["tp_size"] == options["dp_size"] == options["ep_size"] == 4
    assert options["enable_dp_attention"] is True
    definition = DeploymentConfig.create(spec)
    assert definition.recipe.inference_gpus_per_node == 4
    assert definition.rollout_tensor_parallel_size == 1


@pytest.mark.parametrize("context,cp", [(16384, 1), (65536, 2), (131072, 4)])
def test_qwen38_context_parallel_token_budget(context, cp):
    spec = load(config_path(f"qwen38-27b-lora-{context // 1024}k"))
    config = backend_config(spec)["miles"]
    assert config["context_parallel_size"] == cp
    assert config["max_tokens_per_gpu"] == context // cp
    assert config["actor_num_gpus_per_node"] == 8


@pytest.mark.parametrize("context,gpus,cp", [(32768, 4, 1), (131072, 8, 2)])
def test_gpt_oss_120b_uses_its_own_weights_and_mxfp4_layout(context, gpus, cp):
    spec = load(config_path(f"gpt-oss-120b-lora-{context // 1024}k"))
    deployment = DeploymentConfig.create(spec)
    trainer = deployment.trainer_settings["miles"]
    serving = deployment.inference_settings

    assert deployment.weights_repo == "openai/gpt-oss-120b"
    assert trainer["hf_checkpoint"] == "/assets/openai/gpt-oss-120b"
    assert deployment.max_context_length == serving["context_length"] == context
    assert spec.inference_gpu == "H200"
    assert spec.inference_gpus_per_node == serving["tp_size"] == 1
    assert serving["moe_runner_backend"] == "marlin"
    assert trainer["actor_num_gpus_per_node"] == gpus
    assert trainer["tensor_model_parallel_size"] == 4
    assert trainer["expert_model_parallel_size"] == gpus
    assert trainer["context_parallel_size"] == cp
    assert trainer["cli_options"]["num_layers"] == 36
    assert trainer["cli_options"]["num_experts"] == 128
    assert "balance_data" not in trainer["cli_options"]
    assert "log_probs_chunk_size" not in trainer["cli_options"]


def test_single_client_recipe_keeps_shared_backend_capacity():
    shared = load(config_path("qwen35-9b-lora-16k"))
    single = load(config_path("qwen35-9b-lora-16k-single"))
    assert single.trainer_max_clients_per_instance == 1
    assert (single.trainer_gpu, single.trainer_gpus_per_node, single.trainer_nodes) == (
        shared.trainer_gpu,
        shared.trainer_gpus_per_node,
        shared.trainer_nodes,
    )
    assert backend_config(single) == backend_config(shared)


def test_frontend_settings_are_loaded_from_the_environment(monkeypatch):
    settings = FrontendSettings(
        platform={"frontend": "test"},
        session_idle_timeout_s=1,
        pool_idle_timeout_s=2,
        sweep_interval_s=3,
    )
    monkeypatch.setenv(FRONTEND_SETTINGS_ENV, json.dumps(settings.__dict__))
    assert frontend_settings_from_env() == settings


@pytest.mark.parametrize(
    "preset",
    [
        "nemotron3-super-120b-a12b-lora-64k",
        "nemotron35-lightning-30b-a3b-lora-64k",
        "nemotron3-ultra-550b-a55b-lora-64k",
    ],
)
def test_legacy_nemotron_does_not_inherit_native_nano_settings(preset):
    spec = load(config_path(preset))
    trainer = backend_config(spec)["miles"]
    assert trainer["megatron_to_hf_mode"] == "bridge"
    assert trainer["lora_type"] == "lora"
    assert "deterministic_mode" not in trainer["cli_options"]
    assert not {
        "MAMBA_DETERMINISTIC",
        "NCCL_ALGO",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO",
        "CUBLAS_WORKSPACE_CONFIG",
    }.intersection(spec.trainer_env)
