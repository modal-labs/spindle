from spindle.configs._loom_lora import LargeMoeLoom


class Config(LargeMoeLoom):
    name = "inkling2-small-lora-128k-loom"
    trainer_image = "loom-v0.3.0"
    inference_image = "sglang-inkling2-a2e3c49-head"
    model = "thinkingmachines/Inkling-2-Small"
    trainer_gpus_per_node = 8
    trainer_memory_mib = 393216
    inference_env = {
        "SGLANG_CACHE_DIR": "/root/.cache/kernel-cache/sglang-inkling2",
    }
    sglang_cfg = {
        **LargeMoeLoom.sglang_cfg,
        "quantization": "inkling2",
        "json_model_override_args": '{"quantization_config": null}',
        "attention_backend": "fa4",
        "bf16_gemm_backend": "torch",
        "page_size": 128,
        "cuda_graph_max_bs_decode": 64,
        "cuda_graph_bs_decode": [1, 2, 4, 8, 16, 32, 64],
        "max_loras_per_batch": 8,
        # The output head needs a returned delta. Triton v2 updates in place.
        "lora_backend": "triton",
        "disable_prefill_cuda_graph": True,
    }


config = Config()
