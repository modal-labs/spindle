from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "deepseek-v41-flash-1214-lora-256k-loom"
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    max_context_length = 262144
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
    }

    backend = "loom"
    trainer_image = "loom-v0.3.0"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    loom_cfg = LoomConfig(
        cp=8,
        ep=8,
        fsdp=1,
        microbatch_tokens=262144,
        activation_checkpointing="layer",
    )

    trainer_max_clients_per_instance = 4
    sampler_persistence_concurrency = 4
    trainer_cpu = 32
    # The Engram tables stay in pinned host memory while loading the other weights.
    trainer_memory_mib = 524288
    trainer_disk_mib = 600_000
    trainer_env = {
        "HF_MODULES_CACHE": "/tmp/huggingface/modules",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
    }

    inference_image = "sglang-v0.5.23-8426953"
    inference_gpu = "B300"
    inference_gpus_per_node = 4
    inference_cpu = 32
    inference_memory_mib = 1_048_576
    inference_disk_mib = 600_000
    inference_max_replicas = 1
    inference_startup_timeout_s = 7200
    inference_target_concurrency = 64
    inference_lora_routing = "affinity"
    inference_env = {
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "0",
        "SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS": "1",
        "SGLANG_DSV4_FP4_EXPERTS": "1",
        "SGLANG_DSV4_FP4_DEQUANT": "0",
        "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL": "1",
        "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP": "0",
        "SGLANG_CACHE_DIR": "/root/.cache/kernel-cache/sglang-0.5.23",
    }
    sglang_cfg = {
        "ep_size": 4,
        "mem_fraction_static": 0.85,
        "chunked_prefill_size": 16384,
        "max_running_requests": 128,
        "max_queued_requests": 16,
        "enable_hierarchical_cache": True,
        "hicache_ratio": 0.75,
        "lora_strict_loading": True,
        "attention_backend": "dsv4",
        "dsv4_attn_backend": "trtllm",
        "trust_remote_code": True,
        "model_loader_extra_config": {"enable_multithread_load": True},
        "weight_loader_drop_cache_after_load": True,
        "weight_loader_disable_mmap": False,
        "disable_shared_experts_fusion": True,
        "cuda_graph_backend_prefill": "breakable",
        "cuda_graph_max_bs_decode": 128,
        "cuda_graph_bs_decode": [1, 2, 4, 8, 16, 32, 64, 128],
        "enable_decoder_swa_bounded_replay": False,
        "json_model_override_args": '{"vision_n_layers": 0, "num_nextn_predict_layers": 0}',
    }


config = Config()
