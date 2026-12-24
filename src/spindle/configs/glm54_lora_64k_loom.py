from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "glm54-lora-64k-loom"
    model = "zai-org/GLM-5.4"
    max_context_length = 65536
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
    }

    backend = "loom"
    trainer_image = "loom-8a8f5ea-glm54"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    loom_cfg = LoomConfig(
        cp=8,
        ep=8,
        fsdp=8,
        microbatch_tokens=65536,
        head_chunk_size=1024,
        activation_checkpointing="layer",
    )
    trainer_max_clients_per_instance = 4
    sampler_persistence_concurrency = 4
    trainer_cpu = 40
    trainer_memory_mib = 1_048_576
    trainer_disk_mib = 900_000

    inference_image = "sglang-526700c-glm54"
    inference_gpu = "B300"
    inference_gpus_per_node = 8
    inference_cpu = 40
    inference_memory_mib = 1_310_720
    inference_disk_mib = 900_000
    inference_max_replicas = 1
    inference_startup_timeout_s = 7200
    inference_target_concurrency = 64
    inference_env = {
        "SGLANG_OPT_GLM_LOOP_BATCH_INVARIANT": "1",
        "SGLANG_OPT_GLM_LOOP_CUDNN_ATTENTION": "1",
        "SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC": "1",
        "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK": "small",
        "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "0",
        "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB": "131072",
        "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING": "0",
        "TRITON_DEFAULT_FP_FUSION": "1",
    }
    sglang_cfg = {
        "ep_size": 8,
        "attn_dp_size": 1,
        "quantization": "mxfp8",
        "attention_backend": "dsa",
        "dsa_prefill_backend": "trtllm",
        "dsa_decode_backend": "trtllm",
        "dsa_topk_backend": "flashinfer",
        "kv_cache_dtype": "bfloat16",
        "moe_a2a_backend": "none",
        "disable_shared_experts_fusion": True,
        "enforce_disable_flashinfer_allreduce_fusion": True,
        "fp8_gemm_runner_backend": "flashinfer_cutlass",
        "enable_fp32_lm_head": True,
        "disable_flashinfer_autotune": True,
        "disable_prefill_cuda_graph": True,
        "cuda_graph_backend_decode": "full",
        "cuda_graph_bs_decode": [1, 4, 8, 16, 17, 32, 64, 96, 128],
        "chunked_prefill_size": 4096,
        "max_running_requests": 128,
        "max_queued_requests": 512,
        "max_loaded_loras": 16,
        "max_loras_per_batch": 6,
        "mem_fraction_static": 0.74,
        "weight_loader_disable_mmap": False,
        "model_loader_extra_config": '{"num_threads":2}',
    }


config = Config()
