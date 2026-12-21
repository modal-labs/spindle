from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "qwen35-0-8b-lora-32k-loom"
    model = "Qwen/Qwen3.5-0.8B"
    max_context_length = 32768

    backend = "loom"
    trainer_image = "loom-v0.3.0"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 2
    loom_cfg = LoomConfig(
        cp=1,
        ep=1,
        fsdp=1,
        microbatch_tokens=32768,
        head_chunk_size=8192,
    )

    trainer_max_clients_per_instance = 8
    sampler_persistence_concurrency = 8
    trainer_cpu = 32
    trainer_memory_mib = 131072

    inference_image = "sglang-v0.5.23-6ce41f3"
    inference_gpu = "B200"
    inference_memory_mib = 65536


config = Config()
