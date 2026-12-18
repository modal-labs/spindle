from spindle.configuration import BaseConfig


class LoomLora32k(BaseConfig):
    backend = "loom"
    max_context_length = 32768
    trainer_gpu = "B300"
    trainer_gpus_per_node = 2
    trainer_cpu = 32
    trainer_memory_mib = 131072
    trainer_max_clients_per_instance = 2
    inference_gpu = "B200"
    inference_memory_mib = 65536


class GptOssLora32k(LoomLora32k):
    loom_cfg = {"fsdp": 1}
    inference_gpu = "H200"
