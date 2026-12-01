from spindle.configuration import BaseConfig


class Config(BaseConfig):
    """Training-only LoRA for the MiniMax-H3 video and audio transformer.

    Clients send flow-matching examples; see spindle.backends.minimax_h3_lora
    for the datum layout. A 3 s 768p clip takes about 14 s per step on one H200.
    """

    name = "minimax-h3-ref2va-lora"
    model = "MiniMaxAI/MiniMax-H3"
    weights_allow_patterns = ["Ref2VA/transformer/*"]
    backend = "minimax_h3"
    trainer_image = "diffusers-0.43.0"
    sampling_enabled = False
    trainer_gpu = "H200"
    trainer_cpu = 16
    trainer_memory_mib = 262144
    trainer_max_clients_per_instance = 4
    minimax_h3_cfg = {"family": "ref2va", "max_lora_slots": 4}


config = Config()
