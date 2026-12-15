from spindle.configs.qwen36_35b_a3b_lora_32k import Config as Parent


class Config(Parent):
    name = "qwen4-35b-a3b-lora-32k"
    trainer_image = "miles-v0.2.0-f700fd1-qwen4"
    inference_image = "sglang-v0.5.23-0c95f1a-qwen4"
    model = "Qwen/Qwen4-35B-A3B"
    weights_revision = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 4
    trainer_cpu = 64
    trainer_memory_mib = 524288
    trainer_max_clients_per_instance = 4
    trainer_env = {
        **Parent.trainer_env,
        "HF_MODULES_CACHE": "/tmp/huggingface/modules",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
    }
    inference_gpu = "B300"
    inference_gpus_per_node = 1
    inference_cpu = 32
    inference_memory_mib = 262144
    inference_max_replicas = 2
    inference_target_concurrency = 32
    overrides = {
        "miles_cfg.model_type": "qwen4-35B-A3B",
        "miles_cfg.megatron_to_hf_mode": "raw",
        "miles_cfg.lora_type": "canonical_lora",
        "miles_cfg.target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "gate_up_proj",
            "down_proj",
            "lm_head",
        ],
        "miles_cfg.tensor_model_parallel_size": 1,
        "miles_cfg.expert_model_parallel_size": 4,
        "miles_cfg.max_lora_slots": 4,
        "miles_cfg.cli_options.moe_permute_fusion": False,
        "miles_cfg.cli_options.deterministic_mode": True,
        "miles_cfg.cli_options.experts_shared_outer_loras": True,
        "miles_cfg.cli_options.custom_model_provider_path": (
            "miles_plugins.models.qwen3_8_next.model_provider."
            "get_qwen3_8_next_model_provider"
        ),
        "sglang_cfg.max_loaded_loras": 16,
        "sglang_cfg.lora_backend": "triton_v2",
        "sglang_cfg.moe_runner_backend": "lora_cutedsl",
        "sglang_cfg.tp_size": 1,
        "sglang_cfg.max_running_requests": 64,
        "sglang_cfg.max_queued_requests": 64,
        "sglang_cfg.dtype": "bfloat16",
        "sglang_cfg.trust_remote_code": True,
        "sglang_cfg.attention_backend": "trtllm_mha",
        "sglang_cfg.page_size": 64,
        "sglang_cfg.cuda_graph_backend_prefill": "breakable",
        "sglang_cfg.linear_attn_prefill_backend": "flashinfer",
        "sglang_cfg.mamba_ssm_dtype": "float32",
        "sglang_cfg.experts_shared_outer_loras": True,
    }


config = Config()
