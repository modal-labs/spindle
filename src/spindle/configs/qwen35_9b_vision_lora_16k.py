from spindle.configs.qwen35_9b_lora_16k import Config as Parent


class Config(Parent):
    name = "qwen35-9b-vision-lora-16k"
    trainer_image = "miles-v0.2.0-9e5c16c"
    inference_image = "sglang-v0.5.23-0c95f1a"
    model = "Qwen/Qwen3.5-9B"
    overrides = {
        "miles_cfg.megatron_to_hf_mode": "raw",
        "miles_cfg.lora_type": "canonical_lora",
        "miles_cfg.cli_options.custom_model_provider_path": (
            "miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider"
        ),
        "miles_cfg.cli_options.multimodal_token_space_processing": True,
        "miles_cfg.cli_options.sglang_enable_token_space_processor": True,
    }


config = Config()
