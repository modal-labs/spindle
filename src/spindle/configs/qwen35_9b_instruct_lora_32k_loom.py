from spindle.configs._loom_lora import LoomLora32k


class Config(LoomLora32k):
    name = "qwen35-9b-instruct-lora-32k-loom"
    trainer_image = "loom-v0.1.0"
    inference_image = "sglang-v0.5.23-6ce41f3"
    model = "Qwen/Qwen3.5-9B"
    loom_cfg = {"fsdp": 2}


config = Config()
