from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "qwen35-35b-a3b-lora-32k-loom"
    model = "Qwen/Qwen3.5-35B-A3B"
    max_context_length = 32768

    backend = "loom"
    trainer_image = "loom-v0.3.0"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 2
    loom_cfg = LoomConfig(cp=2, ep=2, fsdp=2, microbatch_tokens=65536)

    trainer_max_clients_per_instance = 2
    trainer_cpu = 32
    trainer_memory_mib = 131072

    inference_image = "sglang-v0.5.23-6ce41f3"
    inference_gpu = "B200"
    inference_gpus_per_node = 2
    inference_memory_mib = 196608
    sglang_cfg = {"moe_runner_backend": "lora_cutedsl"}


config = Config()
