"""Describe a LoRA sampler pool as a Stitch run."""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import modal
from stitch import Clocks, PoolConfig, RunConfig, SGLangConfig

from spindle.deployments import DeploymentConfig
from spindle.inference.serving import SGLANG_ENV
from spindle.inference.sglang_plugin import (
    ADAPTERS_ENV,
    BASE_MODEL_ENV,
    FRONTEND_ENV,
    OPTIONS_ENV,
    POOL_APP_ENV,
    REQUIRED_FLAG,
)

from .deployment_apps import deployment_env, gpu_request
from .image_dependencies import ignore_config_source
from .kernel_cache import KERNEL_CACHE_ROOT
from .lora_pool import LoraPoolSpec
from .sampler_storage import BULLETIN_ROOT

COMPILE_CACHE_VOLUME_NAME = "spindle-compile-cache"
DEFAULT_ROUTING_REGION = "us-east"
# Stitch warms up each replica with one batch this large and exits if SGLang rejects any of it.
WARMUP_REQUESTS = 16

logger = logging.getLogger(__name__)


def build_engine_image(sampler_image: modal.Image, app: modal.App) -> str:
    """Add Spindle's SGLang plugin to a sampler image; returns the new image's ID."""
    # Modal adds no layers on top of an image that ends in mounted source.
    image = modal.Image.from_id(sampler_image.build(app).object_id)
    image = image.add_local_python_source(
        "spindle", copy=True, ignore=ignore_config_source
    ).run_commands("cd /root && python3 -m spindle.inference.sglang_plugin")
    return image.build(app).object_id


def run_config(
    deployment: DeploymentConfig,
    pool: LoraPoolSpec,
    platform: dict[str, Any],
    image_id: str,
) -> RunConfig:
    recipe = deployment.recipe
    options = deployment.inference_settings
    storage = platform["storage"]
    region = platform["modal"]["region"]
    if pool.definition_id != deployment.definition_id:
        raise ValueError("pool does not match deployment")
    return RunConfig(
        run_id=pool.run_id,
        image=image_id,
        volumes={
            "/assets": storage["assets"],
            "/checkpoints": storage["checkpoints"],
            BULLETIN_ROOT: storage["bulletin"],
        },
        checkpoint=deployment.asset_path,
        # Stitch needs a versions folder, which LoRA pools leave empty.
        versions="/checkpoints",
        adapters=BULLETIN_ROOT,
        engine=SGLangConfig(
            # Stitch reads these flags; the plugin applies the rest.
            server_args={
                "--enable-lora": "",
                REQUIRED_FLAG: "",
                "--max-loras-per-batch": str(options["max_loras_per_batch"]),
                # Keep SGLang's own defaults where the launcher's differ.
                "--model-loader-extra-config": "{}",
                "--decode-log-interval": "40",
            },
            env=_engine_env(deployment, pool, platform),
        ),
        pool=PoolConfig(
            gpu=gpu_request(recipe.inference_gpu, recipe.inference_gpus_per_node),
            cpu=recipe.inference_cpu,
            memory=recipe.inference_memory_mib,
            ephemeral_disk=recipe.inference_disk_mib or None,
            min_containers=recipe.inference_min_replicas,
            max_containers=recipe.inference_max_replicas,
            target_concurrency=recipe.inference_target_concurrency
            or deployment.sampler_layout.request_capacity(
                options["max_running_requests"]
            ),
            scaleup_window=recipe.inference_scaleup_window_s,
            scaledown_window=recipe.inference_scaledown_window_s,
            startup_timeout=recipe.inference_startup_timeout_s,
            exit_grace_period=300,
            routing_region=region or DEFAULT_ROUTING_REGION,
            compute_region=region,
        ),
        compile_cache=COMPILE_CACHE_VOLUME_NAME,
        # The frontend stops idle pools; Stitch would drop min_containers to 0 first.
        clocks=Clocks(idle=math.inf),
    )


def _sglang_options(deployment: DeploymentConfig) -> dict[str, Any]:
    options = deployment.inference_settings
    queued = options.get("max_queued_requests")
    if queued is None or queued >= WARMUP_REQUESTS:
        return options
    logger.warning(
        "%s sets sglang_cfg.max_queued_requests=%d; using %d so the sampler can "
        "queue its warm-up requests",
        deployment.name,
        queued,
        WARMUP_REQUESTS,
    )
    return {**options, "max_queued_requests": WARMUP_REQUESTS}


def _engine_env(
    deployment: DeploymentConfig, pool: LoraPoolSpec, platform: dict[str, Any]
) -> dict[str, str]:
    recipe = deployment.recipe
    env = {
        name: value
        for name, value in deployment_env(recipe.inference_env).items()
        # Stitch keeps its own kernel cache and does not mount Spindle's.
        if not value.startswith(KERNEL_CACHE_ROOT)
    }
    if recipe.inference_lora_routing == "cache_wait":
        env["SGLANG_SPINDLE_ROUTING_OBSERVATIONS"] = "1"
    return {
        **SGLANG_ENV,
        # Split-K speeds up decode-sized LoRA batches on H200 and B200.
        "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
        # A plain HTTP check can pass while the scheduler is stuck.
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "1",
        **env,
        ADAPTERS_ENV: BULLETIN_ROOT,
        "SGLANG_LORA_BACKFILL_ROOTS": BULLETIN_ROOT,
        FRONTEND_ENV: platform["frontend"],
        POOL_APP_ENV: pool.app_name,
        BASE_MODEL_ENV: recipe.model,
        OPTIONS_ENV: json.dumps(_sglang_options(deployment)),
    }
