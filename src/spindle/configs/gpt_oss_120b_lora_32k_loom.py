from spindle.configs._loom_lora import LoomLora32k


class Config(LoomLora32k):
    name = "gpt-oss-120b-lora-32k-loom"
    trainer_image = "loom-v0.1.0"
    inference_image = "sglang-v0.5.23-6ce41f3"
    model = "openai/gpt-oss-120b"
    inference_gpu = "H200"
    trainer_memory_mib = 262144
    inference_memory_mib = 262144


config = Config()
