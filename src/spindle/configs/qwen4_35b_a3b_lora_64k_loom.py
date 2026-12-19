from spindle.configs._loom_lora import LongContextLoom


class Config(LongContextLoom):
    name = "qwen4-35b-a3b-lora-64k-loom"
    trainer_image = "loom-v0.2.0"
    inference_image = "sglang-v0.5.23-0c95f1a-qwen4"
    model = "Qwen/Qwen4-35B-A3B"
    max_context_length = 65536
    trainer_gpus_per_node = 2
    trainer_memory_mib = 262144
    trainer_env = {**LongContextLoom.trainer_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    loom_cfg = {"max_lora_rank": 64}
    inference_memory_mib = 262144
    sglang_cfg = {
        "max_loaded_loras": 16,
        "moe_runner_backend": "lora_cutedsl",
        "max_queued_requests": 64,
        "trust_remote_code": True,
        "disable_prefill_cuda_graph": True,
        "linear_attn_prefill_backend": "flashinfer",
        "mamba_ssm_dtype": "float32",
    }


config = Config()
