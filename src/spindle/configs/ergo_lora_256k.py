from spindle.configuration import BaseConfig


class Config(BaseConfig):
    """Experimental Amazon Ergo LoRA with 256K context.

    Adapters train attention and the shared expert. Routed experts stay frozen:
    BF16 on the trainer, quantized to MXFP8 at load on the sampler.

    Sampler passes over the same tokens route some of them to different experts.
    Clients can ask the sampler to record its routes and have the trainer replay
    them, and can capture sampling probabilities for score centering.
    """

    name = "ergo-lora-256k"
    model = "Amazon-FMR/Ergo-bf16"
    weights_revision = "173c7520f36aca27fd694aeb5835c42b1a182827"
    max_context_length = 262144
    trainer_image = "miles-v0.2.0-d3e5d83-ergo"
    inference_image = "sglang-ergo-497f5cb-admin"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    # On two nodes the 2.2 TB base leaves too little memory for a 256K row.
    trainer_nodes = 4
    trainer_cpu = 64
    trainer_memory_mib = 1_200_000
    trainer_timeout_s = 172800
    trainer_max_clients_per_instance = 2
    trainer_max_clients_per_batch = 1
    miles_cfg = {
        "model_type": "ergo",
        "megatron_to_hf_mode": "raw",
        "lora_type": "canonical_lora",
        "tensor_model_parallel_size": 8,
        "expert_model_parallel_size": 32,
        # Each expert's output is normalized whole, so experts are never split.
        "expert_tensor_parallel_size": 1,
        "max_tokens_per_gpu": 262144,
        "max_lora_slots": 2,
        "max_lora_rank": 32,
        "default_lora_alpha": 64,
        "target_modules": [
            "model.layers.*.attention.wqkv",
            "model.layers.*.attention.wo",
            "model.layers.*.feed_forward.shared_up_proj",
            "model.layers.*.feed_forward.shared_down_proj",
        ],
        "cli_options": {
            "model_name": "ergo",
            "attention_backend": "auto",
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": 1,
            "distributed_timeout_minutes": 120,
            "use_rollout_routing_replay": True,
        },
    }
    stability_info = {
        "routed_experts": "allowed",
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
        # This sampler build cannot capture unfiltered sampling, so requests need a bounded top_k.
        "sampling_probabilities_mode": "support",
    }
    trainer_env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        # Trainer nodes connect over RDMA, not multi-node NVLink.
        "NCCL_MNNVL_ENABLE": "0",
        "NCCL_NVLS_ENABLE": "0",
    }
    inference_gpu = "B300"
    inference_gpus_per_node = 8
    inference_cpu = 32
    # A load peaks near 2,900 GiB of host memory and holds 40 GiB once it ends.
    inference_memory_mib = 2_500_000
    # A sampler takes half an hour to load, so one stays up for the whole run.
    inference_min_replicas = 1
    inference_max_replicas = 1
    # Every rank reads all 2.2 TB, which takes hours from a cold volume.
    inference_startup_timeout_s = 14400
    inference_env = {"SGLANG_NUMA_BIND_V2": "0"}
    sglang_cfg = {
        "tp_size": 8,
        # An expert is never split across ranks, so EP equals TP.
        "ep_size": 8,
        "quantization": "mxfp8",
        "moe_runner_backend": "deep_gemm",
        # Adapters are served with all-reduce expert parallelism only.
        "moe_a2a_backend": "none",
        "attention_backend": "trtllm_mha",
        "enable_fp32_lm_head": True,
        "enable_shared_experts_attn_tp": True,
        # Only the full-attention layers keep every token of a request.
        "swa_full_tokens_ratio": 0.05,
        "lora_backend": "csgmv",
        "enable_return_routed_experts": True,
        "disable_radix_cache": True,
        "chunked_prefill_size": 8192,
        # MXFP8 weights take 138 GiB a GPU; the rest caches about 10M tokens of context.
        "mem_fraction_static": 0.85,
        "max_running_requests": 64,
        "max_queued_requests": 256,
        # Rollouts that overlap training sample several adapter versions at once.
        "max_loaded_loras": 8,
        "max_loras_per_batch": 4,
        "weight_loader_drop_cache_after_load": True,
    }


config = Config()
