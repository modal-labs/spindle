from spindle.configuration import BaseConfig, LoomConfig


class Config(BaseConfig):
    name = "gpt-oss-120b-lora-32k-loom"
    model = "openai/gpt-oss-120b"
    max_context_length = 32768

    backend = "loom"
    trainer_image = "loom-v0.3.0"
    trainer_gpu = "B300"
    trainer_gpus_per_node = 2
    loom_cfg = LoomConfig(cp=2, ep=2, fsdp=1, microbatch_tokens=32768)

    trainer_max_clients_per_instance = 2
    trainer_cpu = 32
    trainer_memory_mib = 262144

    inference_image = "sglang-v0.5.23-6ce41f3"
    inference_gpu = "H200"
    inference_memory_mib = 262144


config = Config()
