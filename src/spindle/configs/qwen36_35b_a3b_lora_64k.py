from spindle.configs.qwen36_35b_a3b_lora_32k import Config as Parent


class Config(Parent):
    name = "qwen36-35b-a3b-lora-64k"
    trainer_image = "miles-v0.1.1-52a7a99"
    inference_image = "sglang-v0.5.23-d05b595"
    max_context_length = 65536
    trainer_gpu = "B300"
    trainer_gpus_per_node = 4
    trainer_cpu = 64
    trainer_memory_mib = 524288
    inference_gpu = "B300"
    inference_gpus_per_node = 1
    inference_target_concurrency = 32
    overrides = {
        "miles_cfg.max_tokens_per_gpu": 65536,
        "miles_cfg.expert_model_parallel_size": 4,
        "sglang_cfg.tp_size": 1,
        "sglang_cfg.attention_backend": "trtllm_mha",
        "sglang_cfg.page_size": 64,
    }


config = Config()
