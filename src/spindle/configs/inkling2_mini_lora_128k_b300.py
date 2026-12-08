"""Text-only Mini LoRA with four context-parallel B300 trainers."""

from spindle.configs.inkling2_mini_lora_8k import Config as MiniConfig


class Config(MiniConfig):
    name = "inkling2-mini-lora-128k-b300"
    trainer_image = "miles-v0.2.0-969e86d-inkling2-mini-cp"
    inference_image = "sglang-inkling2-mini-4625c44-admin"
    max_context_length = 131072
    trainer_gpu = "B300"
    trainer_gpus_per_node = 4
    trainer_cpu = 64
    trainer_memory_mib = 786432
    miles_cfg = {
        **MiniConfig.miles_cfg,
        "context_parallel_size": 4,
        "max_tokens_per_gpu": 32768,
    }
    sglang_cfg = {
        **MiniConfig.sglang_cfg,
        "max_running_requests": 1,
        "max_queued_requests": 4,
        "chunked_prefill_size": 8192,
        "max_prefill_tokens": 8192,
    }


config = Config()
