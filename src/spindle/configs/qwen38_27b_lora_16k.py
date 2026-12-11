from spindle.configuration import BaseConfig


class Config(BaseConfig):
    name = "qwen38-27b-lora-16k"
    trainer_image = "miles-v0.2.0-9e5c16c"
    inference_image = "sglang-v0.5.23-0c95f1a"
    model = "Qwen/Qwen3.8-27B"
    max_context_length = 16384
    trainer_gpu = ["H200", "B300", "B200"]
    trainer_gpus_per_node = 8
    miles_cfg = {
        "model_type": "qwen3.8-27B",
        "tensor_model_parallel_size": 4,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "max_tokens_per_gpu": 16384,
        "max_lora_slots": 6,
        "max_lora_rank": 32,
        "default_lora_alpha": 32,
        "cli_options": {
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": 1,
        },
    }
    trainer_env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    trainer_max_clients_per_instance = 6
    inference_gpu = ["H200", "B300", "B200"]
    sglang_cfg = {
        "tp_size": 1,
        "ep_size": 1,
        "lora_backend": "triton_v2",
        "mem_fraction_static": 0.9,
        "mamba_full_memory_ratio": 0.6,
        "max_running_requests": 32,
        "max_queued_requests": 8,
        "max_loaded_loras": 256,
        "max_loras_per_batch": 8,
        "schedule_policy": "lpm",
    }
    overrides = {
        "miles_cfg.megatron_to_hf_mode": "raw",
        "miles_cfg.lora_type": "canonical_lora",
    }


config = Config()
