"""Text-only Small LoRA on separate eight-B300 trainer and sampler nodes."""

from spindle.configs.inkling2_small_lora_8k_b300 import Config as SmallConfig


class Config(SmallConfig):
    name = "inkling2-small-lora-64k"
    trainer_image = "miles-v0.2.0-e186d97-inkling2-attn"
    inference_image = "sglang-inkling2-a2e3c49-head"
    max_context_length = 65536
    miles_cfg = {
        **SmallConfig.miles_cfg,
        "max_tokens_per_gpu": 65536,
    }


config = Config()
