from spindle.configs._loom_lora import LoomLora32k


class Config(LoomLora32k):
    name = "qwen3-4b-lora-32k-loom"
    trainer_image = "loom-v0.3.0"
    inference_image = "sglang-v0.5.23-6ce41f3"
    model = "Qwen/Qwen3-4B"
    trainer_gpus_per_node = 1


config = Config()
