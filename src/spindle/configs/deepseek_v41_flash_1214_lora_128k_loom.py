from spindle.configs._loom_lora import LargeMoeLoom


class Config(LargeMoeLoom):
    name = "deepseek-v41-flash-1214-lora-128k-loom"
    trainer_image = "loom-v0.2.0"
    inference_image = "sglang-v0.5.23-8426953"
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    trainer_gpus_per_node = 4
    # The Engram tables stay in pinned host memory while loading the other weights.
    trainer_memory_mib = 524288
    loom_cfg = {"activation_checkpointing": "layer"}
    inference_env = {
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "0",
        "SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS": "1",
        "SGLANG_DSV4_FP4_EXPERTS": "1",
        "SGLANG_DSV4_FP4_DEQUANT": "0",
        "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL": "1",
        "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP": "0",
        "SGLANG_CACHE_DIR": "/root/.cache/kernel-cache/sglang-0.5.23",
    }
    sglang_cfg = {
        **LargeMoeLoom.sglang_cfg,
        "attention_backend": "dsv4",
        "dsv4_attn_backend": "trtllm",
        "trust_remote_code": True,
        "model_loader_extra_config": {"enable_multithread_load": True},
        "weight_loader_drop_cache_after_load": True,
        "weight_loader_disable_mmap": False,
        "disable_shared_experts_fusion": True,
        "cuda_graph_backend_prefill": "breakable",
        "cuda_graph_max_bs_decode": 128,
        "cuda_graph_bs_decode": [1, 2, 4, 8, 16, 32, 64, 128],
        "enable_decoder_swa_bounded_replay": False,
        "json_model_override_args": '{"vision_n_layers": 0, "num_nextn_predict_layers": 0}',
    }


config = Config()
