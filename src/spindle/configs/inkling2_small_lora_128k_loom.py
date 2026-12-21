from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "inkling2-small-lora-128k-loom"
    model = "thinkingmachines/Inkling-2-Small"
    max_context_length = 131072
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
    }

    backend = "loom"
    trainer_image = "loom-v0.3.0"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    loom_cfg = LoomConfig(cp=8, ep=8, fsdp=1, microbatch_tokens=131072)

    trainer_max_clients_per_instance = 4
    sampler_persistence_concurrency = 4
    trainer_cpu = 32
    trainer_memory_mib = 393216
    trainer_disk_mib = 600_000
    trainer_env = {
        "HF_MODULES_CACHE": "/tmp/huggingface/modules",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
    }

    inference_image = "sglang-inkling2-a2e3c49-head"
    inference_gpu = "B300"
    inference_gpus_per_node = 4
    inference_cpu = 32
    inference_memory_mib = 1_048_576
    inference_disk_mib = 600_000
    inference_max_replicas = 1
    inference_startup_timeout_s = 7200
    inference_target_concurrency = 64
    inference_lora_routing = "affinity"
    inference_env = {"SGLANG_CACHE_DIR": "/root/.cache/kernel-cache/sglang-inkling2"}
    sglang_cfg = {
        "ep_size": 4,
        "mem_fraction_static": 0.85,
        "chunked_prefill_size": 16384,
        "max_running_requests": 128,
        "max_queued_requests": 16,
        "enable_hierarchical_cache": True,
        "hicache_ratio": 0.75,
        "lora_strict_loading": True,
        "quantization": "inkling2",
        "json_model_override_args": '{"quantization_config": null}',
        "attention_backend": "fa4",
        "bf16_gemm_backend": "torch",
        "page_size": 128,
        "cuda_graph_max_bs_decode": 64,
        "cuda_graph_bs_decode": [1, 2, 4, 8, 16, 32, 64],
        "max_loras_per_batch": 8,
        # The output head needs a returned delta. Triton v2 updates in place.
        "lora_backend": "triton",
        "disable_prefill_cuda_graph": True,
    }


config = Config()
