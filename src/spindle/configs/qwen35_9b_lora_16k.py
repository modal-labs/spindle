from spindle.configuration import BaseConfig


class Config(BaseConfig):
    name = "qwen35-9b-lora-16k"
    trainer_image = "miles-v0.2.0-9e5c16c"
    inference_image = "sglang-v0.5.23-0c95f1a"
    model = "Qwen/Qwen3.5-9B-Base"
    max_context_length = 16384
    trainer_gpu = "H100"
    trainer_gpus_per_node = 4
    trainer_cpu = 16
    trainer_memory_mib = 65536
    miles_cfg = {
        "model_type": "qwen3.5-9B",
        "tensor_model_parallel_size": 4,
        "max_lora_slots": 6,
        "max_lora_rank": 32,
        "default_lora_alpha": 32,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
            # Linear-attention layers.
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
        ],
        "max_tokens_per_gpu": 16384,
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
    inference_gpu = ["B200", "H200"]
    sglang_cfg = {
        "tp_size": 1,
        "lora_backend": "triton_v2",
        "mem_fraction_static": 0.8,
        "max_running_requests": 128,
        "max_queued_requests": 128,
        "max_loaded_loras": 64,
        "max_loras_per_batch": 8,
    }
    overrides = {
        "miles_cfg.megatron_to_hf_mode": "raw",
        "miles_cfg.lora_type": "canonical_lora",
    }


config = Config()
