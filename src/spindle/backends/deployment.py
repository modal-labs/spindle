"""Resolve backend settings before launch; reserve fields owned by Spindle."""

from dataclasses import asdict
from hashlib import sha256

from spindle.backends.loom_config import LoomBackendConfig
from spindle.backends.megatron_config import parse_backend_config
from spindle.backends.miles_config import MilesBackendConfig
from spindle.config_validation import reject_managed_options
from spindle.configuration import BaseConfig
from spindle.stability import RecipeStabilityConfig

ERGO_KV_HEADS = 8
# The reduced-depth types load test checkpoints.
ERGO_MODEL_TYPES = {"ergo", "ergo-4layer", "ergo-4layer-64experts"}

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
    if spec.checkpoint_persistence_concurrency < 1:
        raise ValueError("checkpoint_persistence_concurrency must be positive")
    if spec.backend == "loom":
        loom = LoomBackendConfig.from_recipe(spec, asset_path)
        return {"loom": loom.model_dump(), "checkpoint_dir": "/checkpoints"}
    if spec.backend == "megatron":
        if spec.trainer_nodes != 1:
            raise ValueError("multi-node training currently requires Miles")
        if spec.parameterization != "full":
            raise ValueError("Megatron requires full parameterization")
        if spec.trainer_max_clients_per_instance != 1:
            raise ValueError("FFT trainers admit one client per instance")
        if spec.checkpoint_persistence_concurrency != 1:
            raise ValueError("Megatron requires checkpoint_persistence_concurrency: 1")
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
        if spec.trainer_image.endswith("-ergo"):
            if (
                config.model_type not in ERGO_MODEL_TYPES
                or config.megatron_to_hf_mode != "raw"
            ):
                raise ValueError(
                    "the Ergo trainer requires an ergo model_type and raw mode"
                )
            if (
                config.context_parallel_size != 1
                or config.expert_tensor_parallel_size != 1
            ):
                raise ValueError("Ergo requires CP=expert-TP=1")
            if ERGO_KV_HEADS % config.tensor_model_parallel_size:
                raise ValueError(
                    f"Ergo requires TP to divide its {ERGO_KV_HEADS} KV heads"
                )
        mini_context = spec.trainer_image.endswith("-inkling2-mini-cp")
        inkling2 = (
            spec.trainer_image == "miles-v0.2.0-e186d97-inkling2-attn"
            or spec.trainer_image.endswith("-inkling2-long")
            or spec.trainer_image.endswith("-inkling2-mini-attn")
            or mini_context
        )
        if inkling2:
            if (
                config.model_type not in {"inkling2", "inkling2-mini"}
                or config.megatron_to_hf_mode != "raw"
            ):
                raise ValueError(
                    "the Inkling2 trainer requires an Inkling2 model type and raw mode"
                )
            if mini_context and config.model_type != "inkling2-mini":
                raise ValueError(
                    "the context-parallel image requires model_type inkling2-mini"
                )
            sizes = (
                config.tensor_model_parallel_size,
                config.expert_tensor_parallel_size,
            )
            if not mini_context:
                sizes = (*sizes, config.context_parallel_size)
            if any(size != 1 for size in sizes):
                raise ValueError(
                    "Inkling2 Mini context parallelism requires TP=expert-TP=1"
                    if mini_context
                    else "Inkling2 requires TP=CP=expert-TP=1"
                )
            if spec.trainer_nodes != 1:
                raise ValueError("Inkling2 supports only single-node trainers")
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


def _validate_speculative_masks(spec: BaseConfig) -> None:
    options = spec.sglang_cfg
    algorithm = str(options.get("speculative_algorithm") or "").upper()
    if not algorithm:
        return
    policy = RecipeStabilityConfig.model_validate(spec.stability_info)
    if policy.sampling_mask == "off":
        return
    if algorithm not in {"DFLASH", "DSPARK"}:
        raise ValueError(f"{algorithm} does not support sampling masks")
    if policy.sampling_probabilities_mode == "top_k":
        raise ValueError(
            "Speculative pools require exact probability capture on every backend, "
            "including Loom. Set sampling_probabilities_mode='support' instead of "
            "'top_k' and use greedy sampling or bounded top_k."
        )
    if float(spec.inference_env.get("SGLANG_SIMULATE_ACC_LEN") or 0) > 0:
        raise ValueError(f"{algorithm} sampling masks forbid simulated acceptance")
    thresholds = (
        options.get("speculative_accept_threshold_single"),
        options.get("speculative_accept_threshold_acc"),
    )
    if any(val is not None and float(val) != 1.0 for val in thresholds):
        raise ValueError(
            f"{algorithm} sampling masks require acceptance thresholds of 1.0"
        )


def serving_options(spec, draft_model_path=None):
    options = dict(spec.sglang_cfg)
    reject_managed_options(options, SGLANG_MANAGED)
    _validate_speculative_masks(spec)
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
        if spec.backend == "loom":
            lora = LoomBackendConfig(**trainer["loom"])
            inference.setdefault("dtype", "bfloat16")
            inference.setdefault("max_queued_requests", 32)
            inference.setdefault("max_loaded_loras", 8)
            inference.setdefault("max_loras_per_batch", 4)
            # The MXFP4 experts require SGLang's Marlin path with legacy Triton LoRA.
            inference.setdefault(
                "lora_backend", "triton" if lora.is_gpt_oss else "triton_v2"
            )
            if lora.has_experts:
                reject_managed_options(spec.sglang_cfg, {"experts_shared_outer_loras"})
            if lora.uses_shared_outer_expert_loras:
                inference.setdefault(
                    "moe_runner_backend", "marlin" if lora.is_gpt_oss else "lora_triton"
                )
                inference["experts_shared_outer_loras"] = True
        else:
            lora = MilesBackendConfig(**trainer["miles"])
        inference.update(
            enable_lora=True,
            max_lora_rank=lora.max_lora_rank,
            lora_target_modules=list(lora.peft_target_modules),
        )
        inference.setdefault("max_loaded_loras", 64)
        inference.setdefault("max_loras_per_batch", 8)
    else:
        inference.update(weight_update_staging="cpu", weight_version="0")
    return trainer, inference
