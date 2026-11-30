from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from stitch import Clocks, RunConfig, SGLangConfig, StitchClient, create_run

from spindle.deployments import LORA_SYNC_MODES, DeploymentConfig
from spindle.inference.serving import SGLANG_ENV
from spindle.startup_timing import StartupTimeline

from .deployment_configs import (
    platform_from_env,
    pool_config,
    provision_pool,
)
from .stitch_pool import (
    STITCH_CONTROL_STATE_DICT,
    build_pool_config,
    keepalive_stitch_pool,
    modal_environment,
    resolve_stitch_image,
    sglang_server_args_for_stitch,
    stitch_pool_gateway,
    stop_stitch_pool,
)

logger = logging.getLogger(__name__)

STITCH_ADAPTERS_PREFIX = "/bulletin/stitch_adapters"
STITCH_VERSIONS_MOUNT = "/stitch-versions"

__all__ = [
    "STITCH_ADAPTERS_PREFIX",
    "STITCH_CONTROL_STATE_DICT",
    "STITCH_VERSIONS_MOUNT",
    "LoraPoolSpec",
    "LoraPoolState",
    "build_stitch_run_config",
    "deploy_pool",
    "keepalive_stitch_pool",
    "pool_gateway",
    "sglang_server_args_for_stitch",
    "start_stitch_pool",
    "stitch_adapters_root",
    "stop_pool",
    "validate_lora_sync_mode",
]


def validate_lora_sync_mode(mode: str) -> Literal["in_place", "snapshot"]:
    if mode not in LORA_SYNC_MODES:
        raise ValueError(
            f"inference_lora_sync_mode must be one of {LORA_SYNC_MODES}, got {mode!r}"
        )
    return mode  # type: ignore[return-value]


def stitch_adapters_root(frontend: str, definition_id: str) -> str:
    """Isolated Volume v2 path for one Stitch LoRA pool's multi-LoRA adapters."""
    if Path(definition_id).name != definition_id or not definition_id:
        raise ValueError(f"invalid definition id: {definition_id!r}")
    if Path(frontend).name != frontend or not frontend:
        raise ValueError(f"invalid frontend: {frontend!r}")
    return f"{STITCH_ADAPTERS_PREFIX}/{frontend}-lora-{definition_id}"


@dataclass(frozen=True)
class LoraPoolSpec:
    definition_id: str
    frontend: str = "spindle"

    def __post_init__(self) -> None:
        if Path(self.definition_id).name != self.definition_id:
            raise ValueError(f"invalid definition id: {self.definition_id!r}")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LoraPoolSpec:
        return cls(
            definition_id=str(value["definition_id"]),
            frontend=str(value.get("frontend", "spindle")),
        )

    @property
    def run_id(self) -> str:
        return f"{self.frontend}-lora-{self.definition_id}"

    @property
    def app_name(self) -> str:
        return f"stitch-{self.run_id}"

    @property
    def adapters_root(self) -> str:
        return stitch_adapters_root(self.frontend, self.definition_id)

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    def env(self) -> dict[str, str]:
        return {
            "SPINDLE_LORA_POOL_APP_NAME": self.app_name,
            "SPINDLE_LORA_POOL_DEFINITION_ID": self.definition_id,
        }


@dataclass(frozen=True)
class LoraPoolState:
    """Persisted Stitch control-plane coordinates for one LoRA pool."""

    definition_id: str
    frontend: str
    app_name: str
    run_id: str
    control_url: str
    inference_url: str
    start_id: str
    mode: str
    adapters_root: str

    def __post_init__(self) -> None:
        validate_lora_sync_mode(self.mode)
        if not self.control_url:
            raise ValueError("control_url must be non-empty")
        if not self.inference_url:
            raise ValueError("inference_url must be non-empty")
        if not self.start_id:
            raise ValueError("start_id must be non-empty")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LoraPoolState:
        return cls(
            definition_id=str(value["definition_id"]),
            frontend=str(value.get("frontend", "spindle")),
            app_name=str(value["app_name"]),
            run_id=str(value["run_id"]),
            control_url=str(value["control_url"]).rstrip("/"),
            inference_url=str(value["inference_url"]).rstrip("/"),
            start_id=str(value["start_id"]),
            mode=str(value["mode"]),
            adapters_root=str(value["adapters_root"]),
        )

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def build_stitch_run_config(
    deployment: DeploymentConfig,
    spec: LoraPoolSpec,
    *,
    platform: Mapping[str, Any] | None = None,
    image: str | None = None,
) -> RunConfig:
    """Construct the immutable Stitch RunConfig for one Spindle multi-LoRA pool."""
    if deployment.parameterization != "lora":
        raise ValueError("Stitch LoRA pool requires lora parameterization")
    if spec.definition_id != deployment.definition_id:
        raise ValueError("pool does not match deployment")

    recipe = deployment.recipe
    validate_lora_sync_mode(recipe.inference_lora_sync_mode)
    resolved_platform: Mapping[str, Any] = (
        platform if platform is not None else cast(dict[str, Any], recipe.platform)
    )
    if any(key.startswith("SPINDLE_") for key in recipe.inference_env):
        raise ValueError("SPINDLE_ environment variables are managed by Spindle")

    storage: Mapping[str, str] = resolved_platform["storage"]
    # Keep checkpoint (/assets), versions (/stitch-versions), and adapters (/bulletin)
    # on separate mounts so Stitch mounts /bulletin privately and stages onto NVMe.
    volumes: dict[str, str] = {
        "/assets": str(storage["assets"]),
        STITCH_VERSIONS_MOUNT: str(storage["checkpoints"]),
        "/bulletin": str(storage["bulletin"]),
    }
    env = {
        **SGLANG_ENV,
        "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
        **recipe.inference_env,
    }
    engine = SGLangConfig(
        server_args=sglang_server_args_for_stitch(deployment),
        env=env,
        pause_mode="in_place",
    )
    pool = build_pool_config(deployment, platform=resolved_platform)
    clocks = Clocks(idle=max(float(recipe.pool_idle_timeout_s), 300.0))
    image_ref = (
        image
        if image is not None
        else resolve_stitch_image(recipe.inference_image, resolved_platform)
    )
    return RunConfig(
        run_id=spec.run_id,
        image=image_ref,
        volumes=volumes,
        checkpoint=deployment.asset_path,
        versions=f"{STITCH_VERSIONS_MOUNT}/stitch-unused/{spec.run_id}",
        adapters=spec.adapters_root,
        engine=engine,
        pool=pool,
        clocks=clocks,
    )


def start_stitch_pool(
    control_url: str,
    *,
    mode: str,
    timeout: float = 60.0,
    client_factory: Callable[[str], StitchClient] | None = None,
) -> dict[str, Any]:
    """Idempotently start a Stitch multi-LoRA pool at base weights (-1) in one mode."""
    validated_mode = validate_lora_sync_mode(mode)
    client = (
        client_factory(control_url)
        if client_factory is not None
        else StitchClient(control_url, timeout=timeout)
    )
    reply = client.start(-1, kind="adapters", mode=validated_mode)
    if not isinstance(reply, dict):
        raise RuntimeError("Stitch Control /start returned a non-object response")
    reported_mode = reply.get("adapters_mode")
    if reported_mode is not None and reported_mode != validated_mode:
        raise RuntimeError(
            f"Stitch pool started in mode {reported_mode!r}, expected {validated_mode!r}"
        )
    if not reply.get("start_id") or not reply.get("inference_url"):
        raise RuntimeError(
            f"Stitch Control /start reply missing start_id or inference_url: {reply!r}"
        )
    return reply


async def pool_gateway(spec: LoraPoolSpec) -> str:
    return await stitch_pool_gateway(spec.app_name)


def deploy_pool(
    spec: LoraPoolSpec,
    *,
    config: DeploymentConfig | None = None,
    platform: dict[str, Any] | None = None,
    image: str | None = None,
) -> LoraPoolState:
    """Deploy (or reuse) a Stitch multi-LoRA run and idempotently POST /start."""
    if config is None:
        saved = pool_config(spec.definition_id)
        if saved is None:
            raise ValueError(f"missing deployment config: {spec.definition_id}")
        result = provision_pool(saved, spec, platform or platform_from_env())
        if isinstance(result, LoraPoolState):
            return result
        if isinstance(result, Mapping):
            return LoraPoolState.from_dict(result)
        raise RuntimeError(f"unexpected LoRA pool provision reply: {result!r}")

    resolved_platform: dict[str, Any] = (
        platform
        if platform is not None
        else cast(dict[str, Any], config.recipe.platform)
    )
    mode = validate_lora_sync_mode(config.recipe.inference_lora_sync_mode)
    run_config = build_stitch_run_config(
        config, spec, platform=resolved_platform, image=image
    )
    started_at = time.time()
    environment = resolved_platform["modal"]["environment"]
    with modal_environment(environment):
        run = create_run(run_config)
    reply = start_stitch_pool(run.url, mode=mode)
    state = LoraPoolState(
        definition_id=spec.definition_id,
        frontend=spec.frontend,
        app_name=run.app_name,
        run_id=run_config.run_id,
        control_url=run.url.rstrip("/"),
        inference_url=str(reply["inference_url"]).rstrip("/"),
        start_id=str(reply["start_id"]),
        mode=mode,
        adapters_root=str(run_config.adapters),
    )
    StartupTimeline("sampler-pool", origin=started_at, labels=spec.as_dict()).mark(
        "pool_deployed"
    )
    return state


def stop_pool(spec: LoraPoolSpec) -> None:
    """Stop the Stitch multi-LoRA app and clear persisted control state."""
    stop_stitch_pool(spec.run_id)
