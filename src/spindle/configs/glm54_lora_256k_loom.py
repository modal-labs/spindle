from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "glm54-lora-256k-loom"
    model = "zai-org/GLM-5.4"
    max_context_length = 262144
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
    }

    backend = "loom"
    trainer_image = "loom-v0.3.4"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    loom_cfg = LoomConfig(
        cp=8,
        ep=8,
        fsdp=8,
        microbatch_tokens=262144,
        max_lora_rank=64,
        offload_optimizer_state=1.0,
        activation_checkpointing="layer",
    )
    trainer_max_clients_per_instance = 8
    sampler_persistence_concurrency = 1
    trainer_cpu = 40
    trainer_env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    trainer_memory_mib = 1_048_576
    trainer_disk_mib = 900_000

    inference_image = "sglang-61ba751-glm54"
    inference_gpu = "B300"
    inference_gpus_per_node = 8
    inference_cpu = 40
    inference_memory_mib = 786_432
    inference_disk_mib = 900_000
    inference_max_replicas = 1
    inference_startup_timeout_s = 7200
    inference_target_concurrency = 64
    inference_env = {
        "SGLANG_DETERMINISTIC_NCCL_NCHANNELS": "32",
        "SGLANG_LORA_DENSE_CONFIG_DIR": "/opt/glm54_lora/dense",
        "SGLANG_LORA_MOE_CONFIG_DIR": "/opt/glm54_lora/moe",
    }
    sglang_cfg = {
        "ep_size": 8,
        "moe_runner_backend": "lora_cutedsl",
        "lora_strict_loading": True,
        "weight_loader_disable_mmap": False,
        "enable_deterministic_inference": True,
        "quantization": "mxfp8",
        # Split-K tuning changes prefix scores when the batch crosses 32 rows.
        "flashinfer_autotune_skip_ops": ["mxfp8_gemm"],
        "attention_backend": "dsa",
        "dsa_prefill_backend": "trtllm",
        "dsa_decode_backend": "trtllm",
        "dsa_topk_backend": "flashinfer",
        "kv_cache_dtype": "bfloat16",
        "moe_a2a_backend": "none",
        "disable_shared_experts_fusion": True,
        "enable_fp32_lm_head": True,
        "disable_prefill_cuda_graph": True,
        "cuda_graph_backend_decode": "full",
        "cuda_graph_bs_decode": [1, 4, 8, 16, 17, 32, 64, 96, 128],
        "chunked_prefill_size": 4096,
        "max_running_requests": 128,
        "max_queued_requests": 512,
        "max_loaded_loras": 9,
        "max_loras_per_batch": 9,
        "mem_fraction_static": 0.75,
        "model_loader_extra_config": '{"num_threads":2}',
    }


config = Config()
