"""Text-only Small LoRA with context parallelism on separate eight-B300 nodes."""

from typing import Any, cast

from spindle.configs.inkling2_small_lora_8k_b300 import Config as SmallConfig


class Config(SmallConfig):
    name = "inkling2-small-lora-64k"
    trainer_image = "miles-v0.2.0-8be5730-inkling2-cp"
    inference_image = "sglang-inkling2-a2e3c49-head"
    max_context_length = 65536
    trainer_max_clients_per_batch = 1
    miles_cfg = {
        **SmallConfig.miles_cfg,
        "max_tokens_per_gpu": 8192,
        "context_parallel_size": 8,
        "cli_options": {
            **cast(dict[str, Any], SmallConfig.miles_cfg["cli_options"]),
            "inkling2_attention_backend": "fa4",
            "log_probs_backend": "fused",
        },
    }


config = Config()
