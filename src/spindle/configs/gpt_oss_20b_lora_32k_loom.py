from spindle.configs._loom_lora import GptOssLora32k


class Config(GptOssLora32k):
    name = "gpt-oss-20b-lora-32k-loom"
    trainer_image = "loom-v0.1.0"
    inference_image = "sglang-v0.5.23-6ce41f3"
    model = "openai/gpt-oss-20b"


config = Config()
