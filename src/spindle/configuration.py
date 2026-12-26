"""Flat Python recipes. Modal and the backend validate their own options."""

from copy import deepcopy
from typing import Literal, TypedDict


LoomActivationCheckpointing = Literal[
    "preact_mxfp8", "preact_bf16", "layer", "layer_offload"
]


class LoomConfig(TypedDict, total=False):
    """Configure a Loom trainer in a Spindle recipe.

    `cp`, `ep` and `fsdp` default to 1. Each GPU processes whole documents
    independently unless you set `cp` to the number of trainer GPUs.
    Each group packs up to `microbatch_tokens` tokens, including padding.
    Activation checkpointing defaults to `preact_mxfp8`.
    """

    cp: int
    ep: int
    fsdp: int
    microbatch_tokens: int
    activation_checkpointing: LoomActivationCheckpointing
    max_lora_rank: int
    head_chunk_size: int


def _apply_overrides(values, overrides):
    for path, value in overrides.items():
        parts = path.split(".")
        target = values
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = deepcopy(value)


class BaseConfig:
    platform = {
        "frontend": "spindle",
        "modal": {"environment": None, "region": None},
        "secrets": {
            "api": "spindle-api",
            "sampler_proxy": "spindle-proxy",
            "huggingface": "huggingface-secret",
        },
        "storage": {
            "assets": "spindle-model-assets",
            "checkpoints": "spindle-checkpoints",
            "bulletin": "spindle-snapshot-bulletin",
        },
    }

    name = ""
    model = ""
    # Hugging Face repo for base weights; defaults to ``model``.
    model_weights = ""
    # Commit of the weights repo to download; empty follows its default branch.
    weights_revision = ""
    max_context_length = 16384
    # The model's image placeholder token; set it to accept images when sampling.
    image_token_id = None
    parameterization = "lora"
    backend = "miles"

    trainer_gpu = "H100"
    trainer_gpus_per_node = 1
    trainer_nodes = 1
    # Request an RDMA allocation even for a single trainer node.
    trainer_rdma = False
    trainer_cpu = 8
    trainer_memory_mib = 32768
    trainer_disk_mib = 0
    trainer_max_instances = 1
    trainer_max_clients_per_instance = 1
    # Clients whose forward_backward requests may share one trainer call; None packs all.
    trainer_max_clients_per_batch = None
    trainer_timeout_s = 86400
    trainer_env = {}
    # A built-in trainer image name or module:attribute; empty uses the default.
    trainer_image = ""
    # A built-in sampler image name or module:attribute; empty uses the default.
    inference_image = ""
    checkpoint_persistence_concurrency = 1
    sampler_persistence_concurrency = 8

    inference_gpu = "H100"
    inference_gpus_per_node = 1
    inference_rdma = False
    inference_cpu = 8
    inference_memory_mib = 32768
    inference_disk_mib = 0
    inference_min_replicas = 0
    inference_max_replicas = 8
    # None scales out when a replica's max_running_requests slots are full.
    inference_target_concurrency = None
    # None measures the rate from the pool's own prefills.
    inference_routing_prefill_tokens_per_second = None
    # None allows a gap of 40% of max_running_requests, at least 4.
    inference_routing_balance_absolute = None
    inference_routing_balance_relative = 1.25
    inference_routing_cache_threshold = 0.5
    # None picks cache_wait for LoRA pools with one SGLang data-parallel rank,
    # and affinity otherwise.
    inference_lora_routing = None
    # Single adapter sync mode per Stitch LoRA pool: "in_place" (mutable per-model
    # adapter updated via SGLang /update_lora_adapter, preserving cross-step KV
    # cache) or "snapshot" (immutable per-version directories loaded via
    # lora_backfill_paths). Modes are never mixed within a pool.
    inference_lora_sync_mode = "in_place"
    # None uses Modal's default, which adds replicas as soon as load passes the target.
    inference_scaleup_window_s = None
    inference_scaledown_window_s = 300
    inference_startup_timeout_s = 1200
    inference_env = {}
    # Optional Hugging Face checkpoint used by SGLang speculative decoding.
    # It is downloaded alongside the base model and passed as a local path.
    # NEXTN without a separate draft reuses the target checkpoint.
    inference_draft_model = ""
    inference_draft_model_revision = ""

    loom_cfg: LoomConfig = {}
    miles_cfg = {}
    megatron_cfg = {}
    sglang_cfg = {}
    stability_info = {}
    session_idle_timeout_s = 300
    pool_idle_timeout_s = 300
    sweep_interval_s = 300

    def __init__(self, **kwargs):
        # Copy each ancestor's values before applying its overrides.
        values = {}
        for cls in reversed(type(self).__mro__):
            values.update(
                deepcopy(
                    {
                        key: value
                        for key, value in vars(cls).items()
                        if not key.startswith("_")
                        and key != "overrides"
                        and not callable(value)
                    }
                )
            )
            if cls is BaseConfig:
                # Resolve this default after subclasses and overrides choose the backend.
                values.pop("sampler_persistence_concurrency")
            _apply_overrides(values, vars(cls).get("overrides", {}))
        overrides = kwargs.pop("overrides", {})
        values.update(deepcopy(kwargs))
        _apply_overrides(values, overrides)
        values.setdefault(
            "sampler_persistence_concurrency",
            1
            if values["backend"] == "loom"
            else BaseConfig.sampler_persistence_concurrency,
        )
        self.__dict__.update(values)
