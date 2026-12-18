from spindle.configuration import BaseConfig


class LoomLora32k(BaseConfig):
    backend = "loom"
    max_context_length = 32768
    trainer_gpu = "B300"
    trainer_gpus_per_node = 2
    trainer_cpu = 32
    trainer_memory_mib = 131072
    trainer_max_clients_per_instance = 2
    inference_gpu = "B200"
    inference_memory_mib = 65536


class LongContextLoom(BaseConfig):
    backend = "loom"
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
    }
    trainer_gpu = "B300"
    trainer_cpu = 32
    trainer_max_clients_per_instance = 4
    sampler_persistence_concurrency = 4
    trainer_env = {
        "HF_MODULES_CACHE": "/tmp/huggingface/modules",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
    }
    inference_gpu = "B300"
    inference_cpu = 32
    inference_max_replicas = 1


class LargeMoeLoom(LongContextLoom):
    max_context_length = 131072
    trainer_disk_mib = 600_000
    inference_gpus_per_node = 4
    inference_memory_mib = 1_048_576
    inference_disk_mib = 600_000
    inference_startup_timeout_s = 7200
    inference_target_concurrency = 64
    inference_lora_routing = "affinity"
    sglang_cfg = {
        "ep_size": 4,
        "mem_fraction_static": 0.85,
        "chunked_prefill_size": 16384,
        "max_running_requests": 128,
        "max_queued_requests": 16,
        "enable_hierarchical_cache": True,
        "hicache_ratio": 0.75,
        "lora_strict_loading": True,
    }
