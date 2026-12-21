from spindle.configs.qwen4_35b_a3b_lora_64k_loom import Config as Parent


class Config(Parent):
    name = "qwen4-35b-a3b-lora-256k-loom"
    trainer_image = "loom-v0.3.0"
    inference_image = "sglang-v0.5.23-0c95f1a-qwen4"
    max_context_length = 262144
    overrides = {"loom_cfg.activation_checkpointing": "layer"}


config = Config()
