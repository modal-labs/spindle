from spindle.configs.qwen4_35b_a3b_lora_32k import Config as Parent


class Config(Parent):
    name = "qwen4-35b-a3b-lora-16k"
    trainer_image = "miles-v0.2.0-25bc887-qwen4"
    inference_image = "sglang-v0.5.23-d89d45e-qwen4"
    max_context_length = 16384
    overrides = {**Parent.overrides, "miles_cfg.max_tokens_per_gpu": 16384}


config = Config()
