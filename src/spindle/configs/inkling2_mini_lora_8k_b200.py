"""Experimental text-only Mini LoRA; create clients with train_mlp=False."""

from spindle.configs.inkling2_small_lora_8k_b300 import Config as SmallConfig


class Config(SmallConfig):
    name = "inkling2-mini-lora-8k-b200"
    model = "thinkingmachines/Inkling-2-Mini"
    weights_revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    trainer_image = "miles-v0.2.0-c0bec74-inkling2-mini-attn"
    inference_image = "sglang-inkling2-mini-4625c44-admin"
    trainer_gpu = "B200"
    trainer_gpus_per_node = 1
    trainer_cpu = 32
    trainer_memory_mib = 196608
    trainer_disk_mib = 0
    miles_cfg = {
        **SmallConfig.miles_cfg,
        "model_type": "inkling2-mini",
        "expert_model_parallel_size": 1,
    }
    inference_gpu = "B200"
    inference_gpus_per_node = 1
    inference_cpu = 16
    inference_memory_mib = 98304
    inference_disk_mib = 0
    sglang_cfg = {
        **SmallConfig.sglang_cfg,
        "tp_size": 1,
        "ep_size": 1,
    }


config = Config()
