from spindle.configs._loom_lora import LoomLora32k


class Config(LoomLora32k):
    name = "qwen35-35b-a3b-lora-32k-loom"
    trainer_image = "loom-v0.1.0"
    inference_image = "sglang-v0.5.23-6ce41f3"
    model = "Qwen/Qwen3.5-35B-A3B"
    loom_cfg = {"fsdp": 2}
    inference_gpus_per_node = 2
    inference_memory_mib = 196608
    overrides = {"sglang_cfg.moe_runner_backend": "lora_cutedsl"}


config = Config()
