from spindle.configs._loom_lora import LoomLora32k


class Config(LoomLora32k):
    name = "qwen35-0-8b-lora-32k-loom"
    trainer_image = "loom-v0.2.0"
    inference_image = "sglang-v0.5.23-6ce41f3"
    model = "Qwen/Qwen3.5-0.8B"
    trainer_gpus_per_node = 4
    trainer_max_clients_per_instance = 8
    sampler_persistence_concurrency = 4
    loom_cfg = {"microbatch_tokens": 65536, "head_chunk_size": 8192}


config = Config()
