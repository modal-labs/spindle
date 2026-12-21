from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "qwen4-35b-a3b-lora-256k-loom"
    model = "Qwen/Qwen4-35B-A3B"
    max_context_length = 262144
    stability_info = {
        "sampling_mask": "allowed",
        "sampling_probabilities": "allowed",
    }

    backend = "loom"
    trainer_image = "loom-v0.3.0"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 2
    loom_cfg = LoomConfig(
        cp=2,
        ep=2,
        fsdp=1,
        microbatch_tokens=262144,
        activation_checkpointing="layer",
        max_lora_rank=64,
    )

    trainer_max_clients_per_instance = 4
    sampler_persistence_concurrency = 4
    trainer_cpu = 32
    trainer_memory_mib = 262144
    trainer_env = {
        "HF_MODULES_CACHE": "/tmp/huggingface/modules",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }

    inference_image = "sglang-v0.5.23-0c95f1a-qwen4"
    inference_gpu = "B300"
    inference_cpu = 32
    inference_memory_mib = 262144
    inference_max_replicas = 1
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
