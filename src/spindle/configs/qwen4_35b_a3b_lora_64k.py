from spindle.configs.qwen4_35b_a3b_lora_32k import Config as Parent


class Config(Parent):
    name = "qwen4-35b-a3b-lora-64k"
    trainer_image = "miles-v0.2.0-f700fd1-qwen4"
    inference_image = "sglang-v0.5.23-461c0b0-qwen4"
    max_context_length = 65536
    overrides = {
        **Parent.overrides,
        "miles_cfg.max_tokens_per_gpu": 65536,
        "sglang_cfg.lora_backend": "triton_v2",
        "sglang_cfg.moe_runner_backend": "lora_cutedsl",
    }


config = Config()
