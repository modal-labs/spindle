from spindle.configs.deepseek_v41_flash_lora_8k import Config as Parent


class Config(Parent):
    """DeepSeek-V4.1-Flash 8K LoRA on Blackwell using SM100 triton_v2 FP8 dense decode."""

    name = "deepseek-v41-flash-lora-8k-b300"
    trainer_image = "miles-v0.1.2-99e1ebe"
    inference_image = "sglang-v0.5.23-0c95f1a"
    trainer_gpu = ["B300", "B200"]
    inference_gpu = ["B300", "B200"]
    overrides = {
        "sglang_cfg.lora_backend": "triton_v2",
        "sglang_cfg.mem_fraction_static": 0.88,
        "sglang_cfg.cuda_graph_max_bs_decode": 128,
    }


config = Config()
