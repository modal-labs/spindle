"""Text-only Inkling-2-Mini full-parameter training at 64K on BF16 weights.

Trains on one eight-B300 node and samples on single-B300 replicas.
"""

from typing import Any, cast

from spindle.configs.inkling2_small_lora_8k_b300 import Config as SmallConfig
from spindle.configuration import BaseConfig


class Config(BaseConfig):
    name = "inkling2-mini-fft-64k"
    model = "thinkingmachines/Inkling-2-Mini"
    weights_revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    weights_conversion = "inkling2-bf16"
    parameterization = "full"
    backend = "miles"
    trainer_image = "miles-v0.2.0-e57c01c-inkling2-mini-fft"
    inference_image = "sglang-inkling2-mini-4625c44-admin"
    inference_weight_update = "reload"
    max_context_length = 65536
    trainer_gpu = "B300"
    trainer_gpus_per_node = 8
    trainer_cpu = 64
    trainer_memory_mib = 1_500_000
    trainer_disk_mib = 1_000_000
    trainer_timeout_s = 172800
    sampler_persistence_concurrency = 1
    miles_cfg = {
        "model_type": "inkling2-mini",
        "megatron_to_hf_mode": "raw",
        "tensor_model_parallel_size": 1,
        "expert_model_parallel_size": 8,
        "expert_tensor_parallel_size": 1,
        "context_parallel_size": 2,
        "max_tokens_per_gpu": 32768,
        "cli_options": {
            **cast(dict[str, Any], SmallConfig.miles_cfg["cli_options"]),
            "use_distributed_optimizer": True,
            "inkling2_attention_backend": "fa4",
            "log_probs_backend": "fused",
        },
    }
    trainer_env = SmallConfig.trainer_env
    inference_gpu = "B300"
    inference_gpus_per_node = 1
    inference_cpu = 32
    inference_memory_mib = 393_216
    inference_disk_mib = 524_288
    inference_max_replicas = 8
    # One GRPO group per replica: SGLang runs its eight samples as one batch.
    inference_target_concurrency = 1
    inference_scaledown_window_s = 1800
    inference_startup_timeout_s = 3600
    sglang_cfg = {
        "quantization": "inkling2",
        "json_model_override_args": '{"quantization_config": null}',
        "tp_size": 1,
        "attention_backend": "fa4",
        "bf16_gemm_backend": "torch",
        "page_size": 128,
        "mem_fraction_static": 0.7,
        "chunked_prefill_size": 4096,
        "max_running_requests": 8,
        "max_queued_requests": 64,
    }


config = Config()
