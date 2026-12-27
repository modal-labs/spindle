from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    """Amazon Ergo LoRA on the MXFP4 checkpoint with attention and shared experts."""

    name = "ergo-lora-256k-loom"
    model = "Amazon-FMR/Ergo"
    max_context_length = 262144
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
        # The Ergo sampler requires a bounded top_k for probability capture.
        "sampling_probabilities_mode": "support",
    }

    backend = "loom"
    trainer_image = "loom-v0.4.1"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    loom_cfg = LoomConfig(
        cp=8,
        ep=8,
        fsdp=8,
        microbatch_tokens=262144,
        activation_checkpointing="layer_offload",
    )

    trainer_max_clients_per_instance = 4
    sampler_persistence_concurrency = 4
    trainer_cpu = 64
    # Offloading 64 FP32 layer inputs at 256K takes 512 GiB across the node.
    trainer_memory_mib = 1_048_576
    trainer_disk_mib = 800_000

    inference_image = "sglang-ergo-497f5cb-loom"
    inference_gpu = "B300"
    inference_gpus_per_node = 8
    inference_cpu = 32
    inference_memory_mib = 1_048_576
    inference_disk_mib = 800_000
    inference_max_replicas = 1
    inference_startup_timeout_s = 14400
    inference_target_concurrency = 64
    inference_lora_routing = "affinity"
    inference_env = {"SGLANG_NUMA_BIND_V2": "0"}
    sglang_cfg = {
        "ep_size": 8,
        "moe_runner_backend": "deep_gemm",
        "moe_a2a_backend": "none",
        "attention_backend": "trtllm_mha",
        "enable_fp32_lm_head": True,
        "enable_shared_experts_attn_tp": True,
        "swa_full_tokens_ratio": 0.05,
        "lora_backend": "csgmv",
        "chunked_prefill_size": 8192,
        "mem_fraction_static": 0.85,
        "max_running_requests": 64,
        "max_queued_requests": 256,
        "max_loaded_loras": 8,
        "max_loras_per_batch": 4,
        "weight_loader_drop_cache_after_load": True,
    }


config = Config()
