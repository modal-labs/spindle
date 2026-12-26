"""Shared Stitch v0.2.1 pool configuration, deployment, and control helpers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import Generator, Mapping, Sequence
from typing import Any

import modal
from stitch import PoolConfig, StitchClient, stop_run

from spindle.deployments import DeploymentConfig

STITCH_CONTROL_STATE_DICT = "stitch-control-state"
# SGLang BooleanOptionalAction flags that default to True and need --no-<flag> when False.
_BOOLEAN_OPTIONAL_FALSE_FLAGS = frozenset(
    {
        "enable_decoder_swa_bounded_replay",
        "enable_multimodal",
    }
)
# Managed directly by Stitch's SGLang engine wrapper.
_STITCH_MANAGED_SGLANG_KEYS = frozenset({"weight_update_staging", "weight_version"})


def proxy_auth_headers() -> dict[str, str]:
    return {
        "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
        "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
    }


def is_stitch_sglang_image(
    image_name: str, *, image_override: str | None = None
) -> bool:
    """True when the sampler image includes Stitch SGLang's BPXZ0002 LoRA loader."""
    for candidate in (image_name, image_override):
        if not candidate:
            continue
        if candidate.startswith(
            ("sglang-stitch-", "radixark/miles:")
        ) or candidate.endswith(":image_11_stitch_v101"):
            return True
    return False


def lora_codecs_for_image(
    image_name: str, *, image_override: str | None = None
) -> list[str]:
    """Advertise BPXZ0002 only on Stitch SGLang images; fall back to safetensors elsewhere."""
    if is_stitch_sglang_image(image_name, image_override=image_override):
        return ["safetensors", "bpxz0002"]
    return ["safetensors"]


def sglang_server_args_for_stitch(deployment: DeploymentConfig) -> dict[str, str]:
    """Translate Spindle's resolved inference_settings to Stitch SGLangConfig.server_args."""
    explicit_disable_mmap = bool(
        deployment.recipe.sglang_cfg.get("weight_loader_disable_mmap")
    )
    args: dict[str, str] = {}
    for key, value in deployment.inference_settings.items():
        if value is None or key in _STITCH_MANAGED_SGLANG_KEYS:
            continue
        if key == "weight_loader_disable_mmap" and not explicit_disable_mmap:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                args[flag] = ""
            elif key in _BOOLEAN_OPTIONAL_FALSE_FLAGS:
                args[f"--no-{key.replace('_', '-')}"] = ""
        elif isinstance(value, (list, tuple)):
            if value:
                args[flag] = " ".join(str(item) for item in value)
        elif isinstance(value, dict):
            args[flag] = json.dumps(value, sort_keys=True, separators=(",", ":"))
        else:
            args[flag] = str(value)
    return args


def resolve_stitch_image(image_name: str, platform: Mapping[str, Any]) -> str:
    """Resolve a Spindle sampler image spec to a Stitch RunConfig.image ref (`im-...` or registry tag)."""
    if image_name.startswith("im-"):
        return image_name
    if "/" in image_name and ":" in image_name:
        return image_name

    from .deployment_apps import DEFAULT_IMAGES, SAMPLER_IMAGES, image_for

    if ":" in image_name:
        modal_image = image_for("sglang", image_name)
    else:
        resolved_name = image_name or DEFAULT_IMAGES["sglang"]
        if resolved_name not in SAMPLER_IMAGES:
            raise ValueError(
                f"unknown sampler image {resolved_name!r}; choose from {sorted(SAMPLER_IMAGES)}"
            )
        modal_image = SAMPLER_IMAGES[resolved_name]
    environment = platform["modal"]["environment"]
    app = modal.App.lookup(
        platform["frontend"], environment_name=environment, create_if_missing=True
    )
    built = modal_image.build(app)
    object_id = getattr(built, "object_id", None)
    if not object_id:
        raise RuntimeError(
            f"built sampler image for {image_name!r} has no Modal object_id"
        )
    return str(object_id)


def gpu_request_for_stitch(gpu: str | Sequence[str], count: int) -> str | list[str]:
    """Modal tries list entries in order and schedules the first type with capacity."""
    if isinstance(gpu, str):
        return f"{gpu}:{count}"
    if not gpu:
        raise ValueError("inference_gpu must not be empty")
    return [f"{name}:{count}" for name in gpu]


def build_pool_config(
    deployment: DeploymentConfig,
    *,
    platform: Mapping[str, Any],
    min_containers: int | None = None,
    max_containers: int | None = None,
    scaledown_window: int | None = None,
) -> PoolConfig:
    recipe = deployment.recipe
    region = platform["modal"]["region"]
    target_concurrency = float(
        recipe.inference_target_concurrency
        or deployment.inference_settings["max_running_requests"]
    )
    experimental_options: dict[str, str | bool | int] = {}
    if recipe.inference_rdma:
        experimental_options["efa_enabled"] = True
        if platform["modal"].get("exclude_reserved_capacity"):
            experimental_options["exclude_reserved_capacity"] = True
    return PoolConfig(
        gpu=gpu_request_for_stitch(
            recipe.inference_gpu, recipe.inference_gpus_per_node
        ),
        cpu=float(recipe.inference_cpu),
        memory=int(recipe.inference_memory_mib),
        ephemeral_disk=int(recipe.inference_disk_mib) or None,
        min_containers=int(
            recipe.inference_min_replicas if min_containers is None else min_containers
        ),
        max_containers=int(
            recipe.inference_max_replicas if max_containers is None else max_containers
        ),
        target_concurrency=target_concurrency,
        scaleup_window=(
            int(recipe.inference_scaleup_window_s)
            if recipe.inference_scaleup_window_s is not None
            else None
        ),
        scaledown_window=int(
            recipe.inference_scaledown_window_s
            if scaledown_window is None
            else scaledown_window
        ),
        startup_timeout=int(recipe.inference_startup_timeout_s),
        exit_grace_period=300,
        routing_region=region or "us-east",
        compute_region=region,
        experimental_options=experimental_options,
        autoscale=False,
    )


async def stitch_pool_gateway(app_name: str) -> str:
    url = await modal.Server.from_name(app_name, "EnginePool").get_url.aio()
    if not url:
        raise RuntimeError(
            f"no gateway URL for {app_name}.EnginePool — deploy the pool first"
        )
    return str(url).rstrip("/")


async def keepalive_stitch_pool(
    control_url: str,
    *,
    start_id: str,
    start: int = -1,
    head: int | None = -1,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Ping Stitch Control /status so idle clocks stay fresh while samplers serve."""
    client = StitchClient(control_url, timeout=timeout)
    return await asyncio.to_thread(
        client.status, start=start, start_id=start_id, head=head
    )


def stop_stitch_pool(run_id: str, *, environment: str | None = None) -> None:
    """Stop a Stitch Modal app and clear its persisted control state."""
    stop_run(
        run_id,
        clear_state=True,
        environment=environment
        if environment is not None
        else os.environ.get("MODAL_ENVIRONMENT"),
    )


@contextlib.contextmanager
def modal_environment(environment: str | None) -> Generator[None, None, None]:
    if not environment:
        yield
        return
    previous = os.environ.get("MODAL_ENVIRONMENT")
    os.environ["MODAL_ENVIRONMENT"] = environment
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MODAL_ENVIRONMENT", None)
        else:
            os.environ["MODAL_ENVIRONMENT"] = previous
