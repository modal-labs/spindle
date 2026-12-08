"""Text-only Mini LoRA with eight context-parallel B300 trainers."""

from spindle.configs.inkling2_mini_lora_128k_b300 import Config as ContextConfig


class Config(ContextConfig):
    name = "inkling2-mini-lora-256k-b300"
    trainer_image = "miles-v0.2.0-969e86d-inkling2-mini-cp"
    inference_image = "sglang-inkling2-mini-4625c44-admin"
    max_context_length = 262144
    trainer_gpus_per_node = 8
    trainer_cpu = 64
    trainer_memory_mib = 1_200_000
    miles_cfg = {**ContextConfig.miles_cfg, "context_parallel_size": 8}


config = Config()
