"""Resolve backend settings before launch; reserve fields owned by Spindle."""

from dataclasses import asdict
from hashlib import sha256
from typing import Any

from spindle.backends.megatron_config import parse_backend_config
from spindle.backends.miles_config import MilesBackendConfig
from spindle.config_validation import reject_managed_options
from spindle.configuration import BaseConfig

MILES_MANAGED = {
    "context_parallel_size",
    "expert_model_parallel_size",
    "expert_tensor_parallel_size",
    "lora_alpha",
    "lora_dropout",
    "lora_type",
    "lora_rank",
    "max_tokens_per_gpu",
    "multi_lora_n_adapters",
    "target_modules",
    "tensor_model_parallel_size",
    "hf_checkpoint",
    "load",
    "pretrained_checkpoint",
    "train_backend",
    "actor_num_nodes",
    "actor_num_gpus_per_node",
    "rollout_num_gpus",
    "debug_train_only",
    "megatron_to_hf_mode",
    "seq_length",
    "pipeline_model_parallel_size",
    "virtual_pipeline_model_parallel_size",
    "colocate",
    "custom_actor",
    "sglang_model_path",
    "use_dynamic_global_batch_size",
    "delay_split_train_data_by_dp",
    "use_dynamic_batch_size",
    "optimizer",
    "gradient_accumulation_fusion",
    "save",
    "save_interval",
    "ckpt_step",
    "rollout_num_gpus_per_engine",
    "num_gpus_per_node",
}

H3_OPTIONS = {"family", "max_lora_slots", "lora_alpha", "gradient_checkpointing"}
H3_SAMPLER_OPTIONS = {"sampler_gpu_snapshot", "large_sampler_gpus"}
# Ulysses splits H3's 56 attention heads evenly over the GPUs.
H3_LARGE_SAMPLER_GPUS = (0, 2, 4, 8)
H3_FAMILY_FOLDERS = {"fl2va": "FL2VA", "ref2va": "Ref2VA"}
H3_LORA_SLOTS = 4

SGLANG_MANAGED = {
    "model_path",
    "model",
    "host",
    "port",
    "context_length",
    "enable_lora",
    "max_lora_rank",
    "lora_target_modules",
    "weight_update_staging",
    "weight_version",
    "api_key",
    "pp_size",
    "lora_paths",
    "dist_init_addr",
    "nnodes",
    "node_rank",
    "tokenizer_path",
    "tokenizer_revision",
    "revision",
    "grpc_mode",
    "smg_grpc_mode",
    "encoder_only",
    "use_ray",
    "disaggregation_mode",
    "speculative_draft_model_path",
    "speculative_draft_model_revision",
}


def backend_config(spec, asset_path="/assets/pending"):
    if (
        spec.trainer_max_clients_per_batch is not None
        and spec.trainer_max_clients_per_batch < 1
    ):
        raise ValueError("trainer_max_clients_per_batch must be positive")
    if spec.backend == "megatron":
        if spec.trainer_nodes != 1:
            raise ValueError("multi-node training currently requires Miles")
        if spec.parameterization != "full":
            raise ValueError("Megatron requires full parameterization")
        if spec.trainer_max_clients_per_instance != 1:
            raise ValueError("FFT trainers admit one client per instance")
        if spec.sampler_persistence_concurrency != 1:
            raise ValueError("Megatron requires sampler_persistence_concurrency: 1")
        settings = spec.megatron_cfg
        reject_managed_options(settings, {"hf_checkpoint", "seq_length"})
        config, _ = parse_backend_config(
            {
                "megatron": {
                    **settings,
                    "hf_checkpoint": asset_path,
                    "seq_length": spec.max_context_length,
                }
            }
        )
        if config.optimizer.optimizer != "adam":
            raise ValueError("Tinker optim_step requires an Adam optimizer")
        config.validate(spec.trainer_gpus_per_node)
        return {"megatron": asdict(config), "checkpoint_dir": "/checkpoints"}
    if spec.backend == "minimax_h3":
        return minimax_h3_config(spec, asset_path)
    if spec.backend != "miles":
        raise ValueError(f"unknown backend: {spec.backend}")
    if spec.parameterization != "lora":
        raise ValueError("Miles requires lora parameterization")
    settings = spec.miles_cfg
    reject_managed_options(
        settings,
        {"hf_checkpoint", "actor_num_gpus_per_node", "actor_num_nodes", "extra_args"},
    )
    reject_managed_options(settings.get("cli_options", {}), MILES_MANAGED)
    config = MilesBackendConfig(
        hf_checkpoint=asset_path,
        actor_num_gpus_per_node=spec.trainer_gpus_per_node,
        actor_num_nodes=spec.trainer_nodes,
        extra_args=("--seq-length", str(spec.max_context_length)),
        **settings,
    )
    if config.world_size % (
        config.expert_model_parallel_size * config.expert_tensor_parallel_size
    ):
        raise ValueError("expert parallel sizes must divide the trainer GPU allocation")
    if spec.trainer_max_clients_per_instance > config.max_lora_slots:
        raise ValueError("max_clients_per_instance exceeds max_lora_slots")
    if spec.trainer_image.startswith("miles-v0.2.0-"):
        if config.megatron_to_hf_mode == "raw" and config.lora_type != "canonical_lora":
            raise ValueError("Miles native LoRA requires lora_type canonical_lora")
        if (
            config.megatron_to_hf_mode == "bridge"
            and config.lora_type == "canonical_lora"
        ):
            raise ValueError(
                "canonical_lora requires megatron_to_hf_mode raw in Spindle"
            )
    elif config.lora_type == "canonical_lora" and (
        not spec.trainer_image
        or spec.trainer_image.startswith(("miles-v0.1.1-", "miles-v0.1.2-"))
    ):
        raise ValueError("canonical_lora requires trainer_image miles-v0.2.0")
    settings = {"miles": config.model_dump(), "checkpoint_dir": "/checkpoints"}
    if spec.trainer_nodes > 1:
        # Captures on the shared volume let every node's shards be assembled.
        settings["capture_dir"] = "/checkpoints/.spindle-captures"
    return settings


def minimax_h3_config(spec: BaseConfig, asset_path: str) -> dict[str, Any]:
    if spec.parameterization != "lora":
        raise ValueError("MiniMax-H3 requires lora parameterization")
    if spec.trainer_nodes != 1 or spec.trainer_gpus_per_node != 1:
        raise ValueError("MiniMax-H3 trains on one GPU")
    settings = {
        key: value
        for key, value in spec.minimax_h3_cfg.items()
        if key not in H3_SAMPLER_OPTIONS
    }
    unknown = set(spec.minimax_h3_cfg) - H3_OPTIONS - H3_SAMPLER_OPTIONS
    if unknown:
        raise ValueError(f"unknown minimax_h3_cfg options: {sorted(unknown)}")
    family = settings.get("family", "ref2va")
    if family not in H3_FAMILY_FOLDERS:
        raise ValueError(f"unknown MiniMax-H3 family: {family!r}")
    folder = H3_FAMILY_FOLDERS[family]
    # Training reads only the transformer; sampling also needs the encoders and VAEs.
    patterns = [[], [f"{folder}/*"]]
    if not spec.sampling_enabled:
        patterns.append([f"{folder}/transformer/*"])
    if spec.weights_allow_patterns not in patterns:
        raise ValueError(
            f"MiniMax-H3 {family} needs weights_allow_patterns in {patterns[1:]}"
        )
    if spec.minimax_h3_cfg.get("large_sampler_gpus", 0) not in H3_LARGE_SAMPLER_GPUS:
        raise ValueError(
            f"minimax_h3_cfg.large_sampler_gpus must be one of {H3_LARGE_SAMPLER_GPUS}"
        )
    slots = settings.get("max_lora_slots", H3_LORA_SLOTS)
    if spec.trainer_max_clients_per_instance > slots:
        raise ValueError("max_clients_per_instance exceeds max_lora_slots")
    return {
        "minimax_h3": {**settings, "family": family, "hf_checkpoint": asset_path},
        "checkpoint_dir": "/checkpoints",
    }


def serving_options(spec, draft_model_path=None):
    options = dict(spec.sglang_cfg)
    reject_managed_options(options, SGLANG_MANAGED)
    tp = options.get("tp_size", spec.inference_gpus_per_node)
    if tp != spec.inference_gpus_per_node:
        raise ValueError("sglang.tp_size must equal the replica GPU allocation")
    if draft_model_path is not None:
        options["speculative_draft_model_path"] = draft_model_path
    return options


def resolve_draft_asset_path(spec):
    if not spec.inference_draft_model:
        return None
    revision = spec.inference_draft_model_revision or "default"
    revision_key = sha256(revision.encode()).hexdigest()[:16]
    return f"/assets/.drafts/{spec.inference_draft_model}/{revision_key}"


def resolve_backend_settings(spec, asset_path):
    base_model = spec.model_weights or spec.model
    if spec.inference_draft_model and spec.inference_draft_model == base_model:
        raise ValueError("inference_draft_model must be different from the base model")
    trainer = backend_config(spec, asset_path)
    if not spec.sampling_enabled:
        return trainer, {}
    if spec.backend == "minimax_h3":
        return trainer, {
            "model_variant": trainer["minimax_h3"]["family"],
            "gpu_snapshot": bool(spec.minimax_h3_cfg.get("sampler_gpu_snapshot")),
            "large_gpus": spec.minimax_h3_cfg.get("large_sampler_gpus", 0),
        }
    draft_model_path = resolve_draft_asset_path(spec)
    if (
        draft_model_path is None
        and spec.sglang_cfg.get("speculative_algorithm") == "NEXTN"
    ):
        draft_model_path = asset_path
    inference = {
        "context_length": spec.max_context_length,
        "tp_size": spec.inference_gpus_per_node,
        "mem_fraction_static": 0.8,
        "max_running_requests": 32,
        "enable_metrics": True,
        "weight_loader_disable_mmap": True,
        **serving_options(spec, draft_model_path),
    }
    if spec.parameterization == "lora":
        miles = MilesBackendConfig(**trainer["miles"])
        inference.update(
            enable_lora=True,
            max_lora_rank=miles.max_lora_rank,
            lora_target_modules=list(miles.peft_target_modules),
        )
        inference.setdefault("max_loaded_loras", 64)
        inference.setdefault("max_loras_per_batch", 8)
    else:
        inference.update(weight_update_staging="cpu", weight_version="0")
    return trainer, inference
