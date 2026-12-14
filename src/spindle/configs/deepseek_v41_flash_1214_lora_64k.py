from spindle.configs.deepseek_v41_flash_lora_64k import Config as Parent


class Config(Parent):
    """DeepSeek-V4.1-Flash-1214 LoRA with 64K context.

    The sampler serves routed experts with native MXFP4 kernels, which need Blackwell.
    """

    name = "deepseek-v41-flash-1214-lora-64k"
    trainer_image = "miles-v0.1.2-99e1ebe"
    inference_image = "sglang-v0.5.23-a1e4ba6"
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    weights_revision = "1589ebaad349c28fa53ee02584ff0b48c1728522"
    inference_gpu = ["B300", "B200"]
    inference_env = {**Parent.inference_env, "SGLANG_DSV4_FP4_DEQUANT": "0"}


config = Config()
