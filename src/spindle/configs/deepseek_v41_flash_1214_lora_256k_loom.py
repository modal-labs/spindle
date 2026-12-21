from spindle.configs.deepseek_v41_flash_1214_lora_128k_loom import Config as Parent


class Config(Parent):
    name = "deepseek-v41-flash-1214-lora-256k-loom"
    trainer_image = "loom-v0.3.0"
    inference_image = "sglang-v0.5.23-8426953"
    max_context_length = 262144
    trainer_gpus_per_node = 8


config = Config()
