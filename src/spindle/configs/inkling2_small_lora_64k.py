"""Text-only Small LoRA with CPU offload on separate eight-B300 nodes."""

from typing import Any, cast

from spindle.configs.inkling2_small_lora_8k_b300 import Config as SmallConfig


class Config(SmallConfig):
    name = "inkling2-small-lora-64k"
    trainer_image = "miles-v0.2.0-ab5232d-inkling2-pinned"
    inference_image = "sglang-inkling2-a2e3c49-head"
    max_context_length = 65536
    trainer_max_clients_per_batch = 1
    miles_cfg = {
        **SmallConfig.miles_cfg,
        "max_tokens_per_gpu": 65536,
        "cli_options": {
            **cast(dict[str, Any], SmallConfig.miles_cfg["cli_options"]),
            "inkling2_long_context": True,
            "log_probs_backend": "fused",
        },
    }


config = Config()
