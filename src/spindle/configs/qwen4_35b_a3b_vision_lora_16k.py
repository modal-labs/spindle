from spindle.configs.qwen4_35b_a3b_lora_16k import Config as Parent


class Config(Parent):
    name = "qwen4-35b-a3b-vision-lora-16k"
    trainer_image = "miles-v0.2.0-6c5c04b-qwen4-vision"
    inference_image = "sglang-v0.5.23-fd07414-qwen4-vision"
    image_token_id = 248056
    overrides = {
        "miles_cfg.cli_options.custom_model_provider_path": (
            "miles_plugins.models.qwen3_8_next.model_provider."
            "get_qwen3_8_next_mm_model_provider"
        ),
        "miles_cfg.cli_options.multimodal_token_space_processing": True,
        "miles_cfg.cli_options.sglang_enable_token_space_processor": True,
        # The trainer's image processor knows this checkpoint under the class the sampler serves it with.
        "miles_cfg.cli_options.sglang_json_model_override_args": (
            '{"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp"}'
        ),
    }


config = Config()
