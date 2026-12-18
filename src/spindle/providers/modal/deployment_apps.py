"""Modal app builders shared by all Python-configured model deployments.

Trainers and inference provisioners are independently deployed apps. Pools are
created on demand with the existing LoRA/FFT pool lifecycle.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypedDict, cast

import httpx
import modal
import modal.config
import modal.experimental

from spindle.deployments import DeploymentConfig
from spindle.inference.serving import (
    SGLANG_ENV,
    retire_container,
    sglang_busy,
    start_fft_sidecar,
    start_lora_sidecar,
    supervise_children,
    terminate,
    wait_http,
    watch_health,
)
from spindle.startup_timing import SAMPLER_COMPONENT, TRAINER_COMPONENT, timeline
from spindle.stability import (
    ALL_CAPTURES,
    MEGATRON_CAPTURES,
    RecipeStabilityConfig,
)
from spindle.usage import ContainerUsage, poll_busy

from .app_tags import app_tags
from .capture_store import ModalDictCaptureStore
from . import (
    deepseek_v41_image,
    glm53_image,
    loom_image,
    miles_v011_image,
    miles_v012_image,
    miles_v020_image,
    miles_qwen4_image,
    miles_qwen4_vision_image,
    qwen4_image,
    qwen4_vision_image,
    rollout_image,
)
from .deployment import image_builder_env, trainer_deployment_env
from .deployment_configs import PLATFORM_ENV
from .fft_pool import FFTPoolSpec, proxy_auth_headers
from .fft_pool import deploy_pool as deploy_fft
from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from . import ergo_image, inkling2_mini_context_image, inkling2_mini_image
from .kernel_cache import (
    KERNEL_CACHE_ENV,
    KERNEL_CACHE_ROOT,
    kernel_cache_volume,
)
from .inkling2_image import image as inkling2_trainer_image
from .inkling2_image import pinned_offload_image as inkling2_pinned_offload_image
from .inkling2_image import context_parallel_image as inkling2_context_parallel_image
from .inkling2_image import (
    head_lora_inference_image as inkling2_head_lora_sampler_image,
)
from .kv import deployment_kv, shared_kv
from .lora_pool import LoraPoolSpec
from .lora_pool import deploy_pool as deploy_lora
from .megatron_image import fla_image as megatron_fla_image
from .megatron_image import image as megatron_image
from .ray_cluster import start_trainer_cluster
from .serve import (
    TorchrunCluster,
    discover_torchrun_cluster,
    run_backend_follower_host,
    run_engine_with_backend,
)
from .usage import USAGE_ROOT, sample_meter, start_usage_meter, usage_volume

# Named images are frozen: add a new name instead of editing one. See docs/deployment-configs.md#images.
# Each entry notes the fork PR that last changed its commit.
TRAINER_IMAGES = {
    "loom-v0.3.0": loom_image.image,
    # https://github.com/modal-projects/miles/pull/69 Add Amazon Ergo LoRA support
    "miles-v0.2.0-fef0326-ergo": ergo_image.trainer_image,
    # https://github.com/modal-projects/miles/pull/61 Qwen4 text LoRA and matched K/V quantization.
    "miles-v0.2.0-f700fd1-qwen4": miles_qwen4_image.image_01_f700fd1,
    # https://github.com/modal-projects/miles/pull/73 Qwen4 multimodal provider with mRoPE in the QSA indexer
    "miles-v0.2.0-6c5c04b-qwen4-vision": miles_qwen4_vision_image.image_01_6c5c04b,
    # https://github.com/modal-projects/miles/pull/63 Mini context parallelism
    "miles-v0.2.0-969e86d-inkling2-mini-cp": inkling2_mini_context_image.trainer_image,
    "miles-v0.2.0-c0bec74-inkling2-mini-attn": inkling2_mini_image.trainer_image,
    # https://github.com/modal-projects/miles/pull/45 Add Inkling2 attention and unembedding multi-LoRA
    "miles-v0.2.0-e186d97-inkling2-attn": inkling2_trainer_image,
    # https://github.com/modal-projects/miles/pull/65 Pinned long-context activation offload
    "miles-v0.2.0-ab5232d-inkling2-pinned": inkling2_pinned_offload_image,
    "miles-v0.2.0-8be5730-inkling2-cp": inkling2_context_parallel_image,
    # https://github.com/modal-projects/miles/pull/16 Support Tinker SDK 0.29+ in Miles' Tinker layer
    "miles-v0.1.1-fdd808c": miles_v011_image.image_01_fdd808c,
    # https://github.com/modal-projects/miles/pull/42 Support per-adapter seeds in the v0.1.1 LoRA slot API
    "miles-v0.1.1-52a7a99": miles_v011_image.image_02_52a7a99,
    # https://github.com/modal-projects/miles/pull/30 Prefetch the DeepSeek-V4.1 Engram tables at load
    "miles-v0.1.2-f2f8447": miles_v012_image.image_01_f2f8447,
    # https://github.com/modal-projects/miles/pull/43 Support per-adapter seeds in the v0.1.2 LoRA slot API (on top of #31)
    "miles-v0.1.2-99e1ebe": miles_v012_image.image_02_99e1ebe,
    # https://github.com/modal-projects/miles/pull/31 Support GLM-5.3 with a pinned provider dependency
    "miles-v0.1.2-464efc9-glm53": miles_v012_image.glm53_image_01_464efc9,
    # https://github.com/modal-projects/miles/pull/43 Support per-adapter seeds in the v0.1.2 LoRA slot API
    "miles-v0.1.2-99e1ebe-glm53": miles_v012_image.glm53_image_02_99e1ebe,
    # https://github.com/modal-labs/spindle/pull/307 miles#43 image with the GLM indexer scored in query blocks
    "miles-v0.1.2-99e1ebe-kpool-glm53": miles_v012_image.glm53_kpool_image_01_99e1ebe,
    # https://github.com/modal-projects/miles/pull/44 Support per-adapter seeds in the v0.2.0 LoRA slot API (on top of #37, Beam LoRA)
    "miles-v0.2.0-8c5de26": miles_v020_image.image_02_8c5de26,
    # https://github.com/modal-projects/miles/pull/49 Native canonical and routed-expert adapters, including Nemotron Nano
    "miles-v0.2.0-e814245": miles_v020_image.image_03_e814245,
    # https://github.com/modal-projects/miles/pull/59 Skip multi-LoRA slots without tokens (on top of #50 and #53)
    "miles-v0.2.0-9e5c16c": miles_v020_image.image_04_9e5c16c,
    # https://github.com/modal-projects/miles/pull/75 Train text-only Qwen3.5 checkpoints, and Bridge models in bf16 when the checkpoint was saved in fp32
    "miles-v0.2.0-9231c96": miles_v020_image.image_05_9231c96,
    # Upstream NVIDIA/Megatron-LM commit; no Spindle fork
    "megatron-2d1fa8d": megatron_image,
    "megatron-2d1fa8d-fla06": megatron_fla_image,
}
ARM64_TRAINER_IMAGES: frozenset[str] = frozenset()
SAMPLER_IMAGES = {
    # https://github.com/modal-projects/sglang/pull/133 Serve LoRA adapters on text-only Qwen3.5 checkpoints
    "sglang-v0.5.23-6ce41f3": rollout_image.image_10_6ce41f3,
    # https://github.com/modal-projects/sglang/pull/129 Release adapter file mappings when loading without an expert range
    "sglang-v0.5.23-8426953": rollout_image.image_09_8426953,
    # https://github.com/modal-projects/sglang/pull/127 + #120 SM100 multi-LoRA decode and Qwen4 serving.
    "sglang-v0.5.23-0c95f1a": rollout_image.image_08_0c95f1a,
    "sglang-v0.5.23-0c95f1a-qwen4": qwen4_image.image_03_0c95f1a,
    # https://github.com/modal-projects/sglang/pull/130 Qwen4 image inputs: PLE placeholder ids and chat image parts
    "sglang-v0.5.23-fd07414-qwen4-vision": qwen4_vision_image.image_01_fd07414,
    # https://github.com/modal-projects/sglang/pull/120 Qwen4 gated QKV LoRA buffer dimensions.
    "sglang-v0.5.23-461c0b0-qwen4": qwen4_image.image_02_461c0b0,
    "sglang-inkling2-mini-4625c44": inkling2_mini_image.sampler_image,
    "sglang-inkling2-mini-4625c44-admin": inkling2_mini_image.authenticated_sampler_image,
    "sglang-inkling2-a2e3c49-head": inkling2_head_lora_sampler_image,
    "sglang-ergo-497f5cb-admin": ergo_image.sampler_image,
    # https://github.com/modal-projects/sglang/pull/104 Exact speculative top-k replay in mixed scoring batches
    "sglang-v0.5.23-3db151a": rollout_image.image_04_3db151a,
    # https://github.com/modal-projects/sglang/pull/103 Build the DSPARK draft block metadata without host sequence lengths
    "sglang-v0.5.23-a1e4ba6": rollout_image.image_05_a1e4ba6,
    "sglang-v0.5.23-e003cf9": rollout_image.image_03_e003cf9,
    # https://github.com/modal-projects/sglang/pull/81 Serve DeepSeek-V4 LoRA on quantized bases
    "sglang-v0.5.21-a3e0e17": deepseek_v41_image.image_01_a3e0e17,
    # https://github.com/modal-projects/sglang/pull/98 Honor the earliest stop in speculative token blocks
    "sglang-v0.5.23-c4182b2": rollout_image.image_01_c4182b2,
    # https://github.com/modal-projects/sglang/pull/98 Honor the earliest stop in speculative token blocks, with GLM-5.3 Flash sampler settings
    "sglang-v0.5.23-c4182b2-glm53": glm53_image.image_01_c4182b2,
    # https://github.com/modal-projects/sglang/pull/110 NemotronH hybrid prefill CUDA graphs on SM100, opt-in as upstream (on top of #105)
    # https://github.com/modal-projects/sglang/pull/106 B200 Triton configs for the virtual-expert MoE LoRA stages
    "sglang-v0.5.23-3bcc277": rollout_image.image_06_3bcc277,
    # https://github.com/modal-projects/sglang/pull/125 Merge trtllm_mla chunked-prefix prefill with natural-log LSEs
    "sglang-v0.5.23-bd07e3b": rollout_image.image_07_bd07e3b,
}
# Used only by configs that leave trainer_image or inference_image empty.
DEFAULT_IMAGES = {
    "loom": "loom-v0.3.0",
    "miles": "miles-v0.1.1-52a7a99",
    "megatron": "megatron-2d1fa8d",
    "sglang": "sglang-v0.5.23-c4182b2",
}
DEFAULT_ARM64_IMAGES: dict[str, str] = {}


def image_for(backend: str, name: str = "") -> modal.Image:
    if not modal.is_local():
        return modal.Image.debian_slim()
    if ":" in name:
        module, attribute = name.rsplit(":", 1)
        return getattr(importlib.import_module(module), attribute)
    kind, images = (
        ("sampler", SAMPLER_IMAGES)
        if backend == "sglang"
        else ("trainer", TRAINER_IMAGES)
    )
    name = name or DEFAULT_IMAGES[backend]
    if name not in images:
        raise ValueError(f"unknown {kind} image {name!r}; choose from {sorted(images)}")
    return images[name]


def build_sampler_image(
    frontend: str, environment: str | None, images: Iterable[str] = ("",)
) -> None:
    """Build the pool image ahead of the first request; pools reuse the cached build."""
    app = modal.App.lookup(
        frontend, environment_name=environment, create_if_missing=True
    )
    for name in dict.fromkeys(images):
        image_for("sglang", name).build(app)


def assets_are_read_only(platform: Mapping[str, Any]) -> bool:
    return bool(platform["storage"].get("assets_read_only", False))


def assets_volume(platform: Mapping[str, Any]) -> modal.Volume:
    storage = platform["storage"]
    environment = storage.get("assets_environment") or None
    read_only = assets_are_read_only(platform)
    modal_env = platform.get("modal", {}).get("environment") or None
    if environment is not None and environment != modal_env and not read_only:
        raise ValueError(
            "cross-environment assets volume requires platform.storage.assets_read_only=True"
        )
    if read_only:
        return modal.Volume.from_name(
            storage["assets"],
            environment_name=environment,
            create_if_missing=False,
        ).read_only()
    return modal.Volume.from_name(
        storage["assets"],
        environment_name=environment,
        create_if_missing=True,
    )


def volumes_for(platform: dict[str, Any]) -> dict[str, modal.Volume]:
    storage = platform["storage"]
    return {
        KERNEL_CACHE_ROOT: kernel_cache_volume,
        "/assets": assets_volume(platform),
        "/checkpoints": modal.Volume.from_name(
            storage["checkpoints"], create_if_missing=True, version=2
        ),
        "/bulletin": modal.Volume.from_name(
            storage["bulletin"], create_if_missing=True, version=2
        ),
        USAGE_ROOT: usage_volume(platform["frontend"]),
    }


def secrets_for(
    platform: dict[str, Any], *, training: bool = False
) -> list[modal.Secret]:
    names = platform["secrets"]
    result = [modal.Secret.from_name(names["api"], required_keys=["TINKER_API_KEY"])]
    if training:
        result.append(
            modal.Secret.from_name(
                names["sampler_proxy"],
                required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
            )
        )
        if names["huggingface"]:
            result.append(modal.Secret.from_name(names["huggingface"]))
    return result


def runs_on_gb200(gpu: str | Iterable[str]) -> bool:
    """Return True for GB200 trainers and reject mixing arm64 GB200 with x86_64 GPUs."""
    raw = (gpu,) if isinstance(gpu, str) else tuple(gpu)
    families = {entry.split(":", 1)[0].strip().upper() for entry in raw}
    if "GB200" in families and families != {"GB200"}:
        raise ValueError(
            "trainer_gpu cannot mix GB200 with other GPU types: "
            "GB200 hosts are arm64 and require an arm64 trainer image"
        )
    return families == {"GB200"}


def _resolve_trainer_image_name(backend: str, configured: str, *, gb200: bool) -> str:
    if ":" in configured:
        return configured
    name = configured or (
        DEFAULT_ARM64_IMAGES[backend]
        if gb200 and backend in DEFAULT_ARM64_IMAGES
        else DEFAULT_IMAGES[backend]
    )
    if name in TRAINER_IMAGES:
        is_arm64 = name in ARM64_TRAINER_IMAGES
        if gb200 and not is_arm64:
            raise ValueError(
                f"GB200 trainers require an arm64 image, got amd64 image {name!r}"
            )
        if not gb200 and is_arm64:
            raise ValueError(f"arm64 trainer image {name!r} can only run on GB200 GPUs")
    return name


def trainer_experimental_options(
    rdma: bool,
    platform: dict[str, Any],
    *,
    fabric_size: int | None = None,
    gb200: bool = False,
) -> dict[str, bool | int]:
    if not rdma and fabric_size is None:
        return {}
    options: dict[str, bool | int] = {}
    if fabric_size is not None:
        options["fabric_size"] = fabric_size
    elif rdma and not gb200:
        options["efa_enabled"] = True
    # Modal accepts this option only on clustered functions.
    if rdma and platform["modal"].get("exclude_reserved_capacity"):
        options["exclude_reserved_capacity"] = True
    return options


class ServerPlacement(TypedDict, total=False):
    routing_region: str
    compute_region: str


def server_placement(region: str | None) -> ServerPlacement:
    if region is None:
        return {}
    return {"routing_region": region, "compute_region": region}


def gpu_request(gpu: str | list[str], count: int) -> str | list[str]:
    """Modal tries list entries in order and schedules the first type with capacity."""
    if isinstance(gpu, str):
        return f"{gpu}:{count}"
    return [f"{name}:{count}" for name in gpu]


def log_scheduled_gpus(role: str) -> None:
    try:
        names = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        logging.getLogger(__name__).exception("query scheduled GPUs")
        return
    print(f"spindle {role} scheduled on {len(names)}x {', '.join(sorted(set(names)))}")


def deployment_env(values: Mapping[str, str]) -> dict[str, str]:
    """Keep user environment overrides separate from Spindle's deployment wiring."""
    if any(key.startswith("SPINDLE_") for key in values):
        raise ValueError("SPINDLE_ environment variables are managed by Spindle")
    return dict(values)


def _stale_trainer_revision(
    saved: DeploymentConfig,
    frontend_app_id: str,
    platform: dict[str, Any],
) -> str | None:
    if not frontend_app_id:
        return None
    try:
        live_row = deployment_kv(
            frontend_app_id,
            platform["modal"]["environment"],
        ).read(saved.definition_id)
        if live_row is None:
            return None
        live = DeploymentConfig.from_registry(live_row)
    except Exception:
        logging.getLogger(__name__).warning(
            "live registry check failed for %s; proceeding with trainer start",
            saved.definition_id,
            exc_info=True,
        )
        return None
    live_revision = live.trainer_revision()
    return None if live_revision == saved.trainer_revision() else live_revision


def _trainer(instance_id: str, config_json: str, frontend_app_id: str) -> None:
    timeline(TRAINER_COMPONENT, instance_id=instance_id).mark(
        "trainer_function_entered"
    )
    saved = DeploymentConfig.model_validate_json(config_json)
    if saved.name != os.environ["SPINDLE_DEFINITION_ID"]:
        raise ValueError("trainer settings do not match the deployed app")
    platform = json.loads(os.environ[PLATFORM_ENV])
    os.environ["SPINDLE_FRONTEND_APP_ID"] = frontend_app_id
    # Only rank 0 checks the live registry so multi-node ranks never split-brain.
    is_head = (
        saved.recipe.trainer_nodes <= 1
        or modal.experimental.get_cluster_info().rank == 0
    )
    if is_head:
        live_revision = _stale_trainer_revision(saved, frontend_app_id, platform)
        if live_revision is not None:
            logging.getLogger(__name__).info(
                "skipping stale trainer call %s for %s (call=%s live=%s)",
                instance_id,
                saved.definition_id,
                saved.trainer_revision(),
                live_revision,
            )
            if saved.recipe.trainer_nodes > 1:
                # Raise so Modal terminates worker ranks instead of idling in wait_for_head.
                raise RuntimeError(
                    f"stale trainer call {instance_id} for {saved.definition_id}"
                )
            return
    log_scheduled_gpus("trainer")
    run_trainer(saved, instance_id, platform)


def build_trainer_app(
    deployment: DeploymentConfig,
    platform: dict[str, Any] | None = None,
    *,
    image: modal.Image | None = None,
) -> tuple[modal.App, modal.Function[[str, str, str], None, None]]:
    if platform is None:
        platform = cast(dict[str, Any], deployment.recipe.platform)
    recipe = deployment.recipe
    app = modal.App(
        deployment.trainer_app_name,
        tags=app_tags("trainer", model=recipe.model, framework=recipe.backend),
    )

    env = {
        **trainer_deployment_env(),
        **deployment_env(recipe.trainer_env),
        "SPINDLE_APP_NAME": platform["frontend"],
        "SPINDLE_DEFINITION_ID": deployment.definition_id,
        PLATFORM_ENV: json.dumps(platform),
    }

    trainer = _trainer
    gb200 = runs_on_gb200(recipe.trainer_gpu)
    if (
        gb200
        and modal.is_local()
        and modal.config.config.get("function_runtime") != "runc"
    ):
        raise ValueError("deploy GB200 trainers with MODAL_FUNCTION_RUNTIME=runc")
    rdma = recipe.trainer_nodes > 1 or recipe.trainer_rdma
    if rdma:
        trainer = modal.clustered(size=recipe.trainer_nodes, rdma=True)(trainer)
    resolved_image = (
        image
        if image is not None
        else image_for(
            recipe.backend,
            _resolve_trainer_image_name(
                recipe.backend, recipe.trainer_image, gb200=gb200
            ),
        )
    )
    fabric_size = recipe.trainer_nodes if gb200 and recipe.trainer_nodes > 1 else None
    trainer = app.function(
        name="trainer",
        include_source=False,
        image=resolved_image,
        gpu=gpu_request(recipe.trainer_gpu, recipe.trainer_gpus_per_node),
        region=platform["modal"]["region"],
        cpu=recipe.trainer_cpu,
        memory=recipe.trainer_memory_mib,
        ephemeral_disk=recipe.trainer_disk_mib or None,
        timeout=recipe.trainer_timeout_s,
        max_containers=None,
        min_containers=0,
        single_use_containers=True,
        volumes={**volumes_for(platform)},
        secrets=secrets_for(platform, training=True),
        env=env,
        experimental_options=trainer_experimental_options(
            rdma, platform, fabric_size=fabric_size, gb200=gb200
        ),
    )(trainer)

    return app, trainer


def run_trainer(
    deployment: DeploymentConfig,
    instance_id: str,
    platform: dict[str, Any] | None = None,
) -> None:
    if platform is None:
        platform = cast(dict[str, Any], deployment.recipe.platform)
    recipe = deployment.recipe
    settings = deployment.trainer_settings
    assets = volumes_for(platform)["/assets"]
    startup = timeline(TRAINER_COMPONENT, instance_id=instance_id)

    async def failed(error: Exception) -> None:
        await shared_kv().put(
            f"deployment_failure:{deployment.definition_id}",
            {"error": str(error), "instance_id": instance_id, "failed_at": time.time()},
        )

    gb200 = runs_on_gb200(recipe.trainer_gpu)
    cluster: TorchrunCluster | None = None
    ray_address: str | None = None
    if recipe.backend == "loom" and recipe.trainer_nodes > 1:
        try:
            cluster = discover_torchrun_cluster(
                recipe.trainer_nodes, nvlink_fabric=gb200
            )
            assets.reload()
        except Exception as exc:
            try:
                is_head = int(modal.experimental.get_cluster_info().rank) == 0
            except Exception:
                is_head = False
            if is_head:
                asyncio.run(failed(exc))
            raise
        startup.mark("cluster_discovered")
    elif recipe.trainer_nodes > 1:
        ray_address = start_trainer_cluster(
            recipe.trainer_nodes,
            before_head=assets.reload,
            before_worker_join=assets.reload,
        )
        if ray_address is None:
            return
        startup.mark("ray_cluster_joined")
    else:
        assets.reload()
        startup.mark("assets_reloaded")
    trainer_ready = threading.Event()
    if recipe.parameterization == "lora" and (cluster is None or cluster.is_head):
        _warm_lora_pool(platform["frontend"], deployment, trainer_ready)
        startup.mark("lora_pool_warm_requested")
    env = {
        **KERNEL_CACHE_ENV,
        **deployment_env(recipe.trainer_env),
        "SPINDLE_APP_NAME": platform["frontend"],
        "SPINDLE_BACKEND_CONFIG": json.dumps(settings),
        "SPINDLE_BASE_MODEL": recipe.model,
        "SPINDLE_DEFINITION_ID": deployment.definition_id,
        "SPINDLE_CHECKPOINT_VOLUME": platform["storage"]["checkpoints"],
        "SPINDLE_BULLETIN_ROOT": "/bulletin",
        "SPINDLE_BULLETIN_VOLUME": platform["storage"]["bulletin"],
        "SPINDLE_SAMPLER_PERSISTENCE_CONCURRENCY": str(
            recipe.sampler_persistence_concurrency
        ),
        "SPINDLE_DEFINITION_REVISION": deployment.definition_id,
    }
    if ray_address is not None:
        env["SPINDLE_RAY_ADDRESS"] = ray_address
    executor, supported_captures = {
        "loom": ("spindle.backends.loom_lora:build_executor", MEGATRON_CAPTURES),
        "miles": ("spindle.backends.miles_lora:build_executor", ALL_CAPTURES),
        "megatron": ("spindle.backends.megatron_fft:build_executor", MEGATRON_CAPTURES),
    }[recipe.backend]

    if cluster is not None and not cluster.is_head:
        run_backend_follower_host(
            executor,
            cluster=cluster,
            backend_env=env,
            nproc=recipe.trainer_gpus_per_node,
        )
        return

    stability_cfg = RecipeStabilityConfig.model_validate(recipe.stability_info)
    frontend_app_id = os.environ.get("SPINDLE_FRONTEND_APP_ID")
    capture_store = (
        ModalDictCaptureStore(
            app_id=frontend_app_id,
            environment_name=platform["modal"]["environment"],
            ttl_seconds=stability_cfg.ttl_seconds,
        )
        if frontend_app_id and supported_captures
        else None
    )

    run_engine_with_backend(
        shared_kv(),  # ty: ignore[invalid-argument-type]
        executor,
        definition_id=deployment.definition_id,
        revision=deployment.trainer_revision(),
        instance_id=instance_id,
        backend_env=env,
        nproc=1 if recipe.backend == "miles" else recipe.trainer_gpus_per_node,
        cluster=cluster,
        max_models=recipe.trainer_max_clients_per_instance,
        checkpoint_persistence_concurrency=recipe.checkpoint_persistence_concurrency,
        sampler_persistence_concurrency=recipe.sampler_persistence_concurrency,
        allow_parallel_sampler_persistence=recipe.backend == "loom",
        max_forward_backward_models=recipe.trainer_max_clients_per_batch,
        on_startup_error=failed,
        on_ready=trainer_ready.set,
        capture_store=capture_store,
        supported_captures=supported_captures,
        auto_apply_mask=recipe.backend == "miles",
        usage=lambda: ContainerUsage(
            start_usage_meter(platform["frontend"]),
            app_name=deployment.trainer_app_name,
            base_model=recipe.model,
            started_at=startup.origin,
        ),
    )


def _warm_lora_pool(
    frontend: str, deployment: DeploymentConfig, trainer_ready: threading.Event
) -> None:
    """Deploy the sampler pool now that a trainer has GPUs, not while it queues."""
    definition_id = deployment.definition_id
    try:
        pool_deploy = modal.Function.from_name(frontend, "ensure_lora_pool").spawn(
            LoraPoolSpec(definition_id, frontend).as_dict()
        )
    except Exception:
        logging.getLogger(__name__).exception("warm LoRA pool %s", definition_id)
        return
    if deployment.recipe.inference_min_replicas == 0:
        threading.Thread(
            target=_start_first_sampler,
            args=(
                pool_deploy,
                deployment.recipe.inference_startup_timeout_s,
                trainer_ready,
            ),
            daemon=True,
        ).start()


def _start_first_sampler(
    pool_deploy: modal.FunctionCall,
    sampler_timeout_s: float,
    trainer_ready: threading.Event,
) -> None:
    """Hold demand on the pool until a sampler answers and the trainer is ready."""
    try:
        gateway = pool_deploy.get()
        deadline = time.monotonic() + sampler_timeout_s
        sampler_ready = False
        with httpx.Client(headers=proxy_auth_headers(), timeout=30) as client:
            while not (sampler_ready and trainer_ready.is_set()):
                try:
                    sampler_ready = client.get(f"{gateway}/health").is_success
                except httpx.HTTPError:
                    sampler_ready = False
                if not sampler_ready and time.monotonic() > deadline:
                    logging.getLogger(__name__).warning(
                        "no sampler within %ss", sampler_timeout_s
                    )
                    return
                time.sleep(10)
    except Exception:
        logging.getLogger(__name__).exception("start first sampler")


def _model_route_dimensions(asset_path: str) -> tuple[int | None, int | None]:
    """Read (num_hidden_layers, num_experts_per_tok) from the model's config.json."""
    config_file = Path(asset_path) / "config.json"
    try:
        raw = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(raw, dict):
        return None, None
    cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    layers = cfg.get("num_hidden_layers")
    topk = (
        cfg.get("num_experts_per_tok")
        or cfg.get("moe_num_experts_per_tok")
        or cfg.get("num_selected_experts")
    )
    return (
        int(layers) if isinstance(layers, int) and layers > 0 else None,
        int(topk) if isinstance(topk, int) and topk > 0 else None,
    )


def build_rollout_app(
    deployment: DeploymentConfig,
    pool: LoraPoolSpec | FFTPoolSpec,
    platform: dict[str, Any] | None = None,
    *,
    image: modal.Image | None = None,
    frontend_app_id: str | None = None,
) -> tuple[modal.App, modal.Server]:
    """Create one frozen-base LoRA pool or one FFT latest/pinned/base pool."""
    if platform is None:
        platform = cast(dict[str, Any], deployment.recipe.platform)
    recipe = deployment.recipe
    lora = recipe.parameterization == "lora"
    if pool.definition_id != deployment.definition_id:
        raise ValueError("pool does not match deployment")
    app = modal.App(
        pool.app_name,
        tags=app_tags("inference", model=recipe.model, framework="sglang"),
    )
    options = deployment.inference_settings
    minimum = recipe.inference_min_replicas
    maximum = recipe.inference_max_replicas
    window = recipe.inference_scaledown_window_s
    if isinstance(pool, FFTPoolSpec):
        minimum = minimum if pool.min_containers is None else pool.min_containers
        maximum = maximum if pool.max_containers is None else pool.max_containers
        window = window if pool.scaledown_window is None else pool.scaledown_window

    server = app.server(
        name="Server",
        include_source=False,
        image=image
        if image is not None
        else image_for("sglang", recipe.inference_image),
        gpu=gpu_request(recipe.inference_gpu, recipe.inference_gpus_per_node),
        cpu=recipe.inference_cpu,
        memory=recipe.inference_memory_mib,
        ephemeral_disk=recipe.inference_disk_mib or None,
        volumes={**volumes_for(platform)},
        secrets=secrets_for(platform),
        env={
            **deployment_env(
                SGLANG_ENV
                # Split-K speeds up decode-sized LoRA batches on H200 and B200.
                | ({"SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1"} if lora else {})
                | recipe.inference_env
                | (
                    {
                        "SGLANG_SPINDLE_ROUTING_OBSERVATIONS": "1",
                    }
                    if lora and recipe.inference_lora_routing == "cache_wait"
                    else {}
                )
            ),
            "SPINDLE_ROLLOUT_CONFIG": json.dumps(
                {
                    "app_name": pool.app_name,
                    "model": recipe.model,
                    "asset_path": deployment.asset_path,
                    "options": options,
                    "startup_timeout_s": recipe.inference_startup_timeout_s,
                    "frontend": platform["frontend"],
                    "bulletin_volume": platform["storage"]["bulletin"],
                    "fft": {
                        "run_id": pool.model_id,
                        "pinned_version": None if pool.latest else pool.version,
                    }
                    if isinstance(pool, FFTPoolSpec)
                    else None,
                }
            ),
            **(
                {"SPINDLE_FRONTEND_APP_ID": resolved_frontend_app_id}
                if (
                    resolved_frontend_app_id := (
                        frontend_app_id or os.environ.get("SPINDLE_FRONTEND_APP_ID")
                    )
                )
                else {}
            ),
        },
        min_containers=minimum,
        max_containers=maximum,
        target_concurrency=recipe.inference_target_concurrency
        or deployment.sampler_layout.request_capacity(options["max_running_requests"]),
        scaleup_window=recipe.inference_scaleup_window_s,
        scaledown_window=window,
        startup_timeout=recipe.inference_startup_timeout_s,
        exit_grace_period=300,
        port=8000,
        experimental_options=trainer_experimental_options(
            recipe.inference_rdma, platform
        ),
        **server_placement(platform["modal"]["region"]),
    )

    server_class = (
        modal.clustered(size=1, rdma=True)(RolloutServer)
        if recipe.inference_rdma
        else RolloutServer
    )
    return app, server(server_class)


class RolloutServer:
    @modal.enter()
    def start(self) -> None:
        self.sidecar = None
        self.sglang = None
        self.busy_poll = None
        self.shutdown = threading.Event()
        settings = json.loads(os.environ["SPINDLE_ROLLOUT_CONFIG"])
        fft = settings["fft"]
        log_scheduled_gpus("sampler")
        startup = timeline(SAMPLER_COMPONENT, pool=settings["app_name"])
        startup.mark("server_enter")

        if os.environ.get("SPINDLE_SGLANG_ADMIN_AUTH") == "1":
            os.environ["SPINDLE_SGLANG_ADMIN_KEY"] = secrets.token_urlsafe(32)
        self.sglang = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "spindle.inference.sglang",
                settings["asset_path"],
                json.dumps(settings["options"]),
            ],
            start_new_session=True,
        )
        try:
            wait_http(
                "http://127.0.0.1:8001/health",
                self.sglang,
                settings["startup_timeout_s"],
            )
            startup.mark("sglang_healthy")
            kwargs = dict(
                port=8000,
                sglang_port=8001,
                bulletin_root="/bulletin",
                bulletin_volume=settings["bulletin_volume"],
            )
            lora_capture_kwargs: dict[str, Any] = {}
            if fft is None:
                frontend_app_id = os.environ.get("SPINDLE_FRONTEND_APP_ID")
                if frontend_app_id:
                    num_layers, experts_per_token = _model_route_dimensions(
                        settings["asset_path"]
                    )
                    lora_capture_kwargs = {
                        "capture_store": "dict",
                        "capture_app_id": frontend_app_id,
                        "capture_num_layers": num_layers,
                        "capture_experts_per_token": experts_per_token,
                    }
            self.sidecar = (
                start_lora_sidecar(**kwargs, **lora_capture_kwargs)  # ty: ignore[invalid-argument-type]
                if fft is None
                else start_fft_sidecar(
                    **kwargs,  # ty: ignore[invalid-argument-type]
                    **fft,
                )
            )
            self.supervisor = supervise_children(
                self.sglang,
                self.sidecar,
                stop=self.shutdown,
                on_exit=retire_container,
            )
            wait_http(
                "http://127.0.0.1:8000/health",
                self.sidecar,
                settings["startup_timeout_s"],
            )
            startup.mark("sidecar_healthy")
        except BaseException:
            self.shutdown.set()
            terminate(self.sidecar)
            terminate(self.sglang)
            raise
        if (meter := sample_meter(settings["frontend"])) is not None:
            busy = sglang_busy(8001)
            try:
                wait_http("http://127.0.0.1:8001/metrics", self.sglang, timeout=30)
                busy()
            except Exception:
                # Without busy time, the pool's cost is split by tokens alone.
                logging.getLogger(__name__).exception(
                    "Can't read SGLang metrics; not recording pool idle time"
                )
            else:
                usage = ContainerUsage(
                    meter,
                    app_name=settings["app_name"],
                    base_model=settings["model"],
                    started_at=startup.origin,
                )
                self.busy_poll = poll_busy(usage, busy)
        if fft is None:
            # FFT sidecars run Stitch's commit-aware watchdog; LoRA sidecars do not.
            watch_health(
                "http://127.0.0.1:8001/health",
                sidecar=self.sidecar,
                engine=self.sglang,
                stop=self.shutdown,
                on_unhealthy=retire_container,
            )

    @modal.exit()
    def stop(self) -> None:
        self.shutdown.set()
        if self.busy_poll is not None:
            self.busy_poll.set()
        terminate(self.sidecar)
        terminate(self.sglang)


def build_inference_app(
    deployment: DeploymentConfig,
    platform: dict[str, Any] | None = None,
    *,
    image: modal.Image | None = None,
) -> tuple[modal.App, modal.Function[..., str, str]]:
    """Deploy the code that provisions this configuration's inference pools."""
    if platform is None:
        platform = cast(dict[str, Any], deployment.recipe.platform)

    if image is None:
        image = (
            modal.Image.debian_slim()
            .apt_install("git")
            .pip_install(
                *CORE_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE, "huggingface-hub"
            )
            .add_local_python_source("spindle", copy=True, ignore=ignore_config_source)
        )
    app = modal.App(
        deployment.inference_app_name,
        tags=app_tags("inference-provisioner", model=deployment.recipe.model),
    )
    inference_name = deployment.name

    @app.function(
        name="provision",
        image=image,
        serialized=True,
        timeout=1800,
        env={**image_builder_env()},
    )
    def provision(
        config_json: str,
        pool_data: dict[str, Any],
        frontend_app_id: str | None = None,
    ) -> str:
        saved = DeploymentConfig.model_validate_json(config_json)
        if saved.name != inference_name:
            raise ValueError("inference settings do not match the deployed app")
        if pool_data["definition_id"] != saved.definition_id:
            raise ValueError("pool definition does not match deployment")
        if saved.parameterization == "lora":
            lora_kwargs: dict[str, Any] = {"config": saved, "platform": platform}
            if frontend_app_id:
                lora_kwargs["frontend_app_id"] = frontend_app_id
            return deploy_lora(LoraPoolSpec.from_dict(pool_data), **lora_kwargs)
        return deploy_fft(
            FFTPoolSpec.from_dict(pool_data), config=saved, platform=platform
        )

    return app, provision
