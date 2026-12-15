from spindle.configs.deepseek_v41_flash_lora_32k import Config as Parent


class Config(Parent):
    """DeepSeek-V4.1-Flash LoRA with 128K context."""

    name = "deepseek-v41-flash-lora-128k"
    trainer_image = "miles-v0.1.2-99e1ebe"
    inference_image = "sglang-v0.5.23-c4182b2"
    max_context_length = 131072
    trainer_gpu = "B300"
    overrides = {
        "miles_cfg.context_parallel_size": 2,
        "miles_cfg.max_tokens_per_gpu": 65536,
        "miles_cfg.cli_options.allgather_cp": True,
        "miles_cfg.dynamic_batch_size": True,
        "miles_cfg.cli_options.qkv_format": "thd",
        "sglang_cfg.mem_fraction_static": 0.85,
    }


config = Config()
