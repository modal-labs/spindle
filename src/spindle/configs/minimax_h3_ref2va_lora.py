from spindle.configuration import BaseConfig


class Config(BaseConfig):
    """LoRA training and video sampling for the MiniMax-H3 video and audio model.

    Clients send flow-matching examples; see spindle.backends.minimax_h3_lora
    for the datum layout. A 3 s 768p clip takes about 14 s per step on one H200.
    Sampling returns MP4 bytes; see spindle.inference.video for the prompt format.
    """

    name = "minimax-h3-ref2va-lora"
    model = "MiniMaxAI/MiniMax-H3"
    weights_allow_patterns = ["Ref2VA/*"]
    backend = "minimax_h3"
    trainer_image = "diffusers-0.43.0"
    trainer_gpu = "H200"
    trainer_cpu = 16
    trainer_memory_mib = 262144
    trainer_max_clients_per_instance = 4
    minimax_h3_cfg = {"family": "ref2va", "max_lora_slots": 4, "large_sampler_gpus": 4}
    inference_image = "sglang-diffusion-0.5.23"
    inference_gpu = "H200"
    inference_cpu = 16
    inference_memory_mib = 262144
    inference_max_replicas = 2


config = Config()
