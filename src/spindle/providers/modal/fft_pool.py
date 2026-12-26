from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, cast

from stitch import Clocks, RunConfig, SGLangConfig, StitchClient, create_run

from spindle.deployments import DeploymentConfig
from spindle.inference.fft_bulletin import FFTSnapshotBulletin, VersionRef
from spindle.inference.serving import SGLANG_ENV
from spindle.startup_timing import StartupTimeline

from .deployment_configs import (
    platform_from_env,
    pool_config,
    provision_pool,
)
from .stitch_pool import (
    build_pool_config,
    modal_environment,
    proxy_auth_headers,
    resolve_stitch_image,
    sglang_server_args_for_stitch,
    stitch_pool_gateway,
    stop_stitch_pool,
)

logger = logging.getLogger(__name__)

FFT_VERSIONS_PREFIX = "/bulletin/full"

__all__ = [
    "FFT_VERSIONS_PREFIX",
    "FFTPoolSpec",
    "FFTPoolState",
    "build_stitch_run_config",
    "deploy_pool",
    "fft_versions_root",
    "pool_gateway",
    "proxy_auth_headers",
    "start_stitch_pool",
    "stop_pool",
]


def fft_versions_root(model_id: str, bulletin_root: str = "/bulletin") -> str:
    """Volume v2 path holding one FFT model's versioned gpu-delta chain."""
    if not model_id or Path(model_id).name != model_id or model_id in {".", ".."}:
        raise ValueError(f"invalid FFT model id: {model_id!r}")
    return f"{bulletin_root.rstrip('/')}/full/{model_id}"


@dataclass(frozen=True)
class FFTPoolSpec:
    definition_id: str
    model_id: str
    latest: bool
    version: int
    min_containers: int | None = None
    max_containers: int | None = None
    scaledown_window: int | None = None
    frontend: str = "spindle"

    @classmethod
    def base(cls, definition_id: str, frontend: str = "spindle") -> FFTPoolSpec:
        return cls(definition_id, "base", False, 0, frontend=frontend)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FFTPoolSpec:
        return cls(**{f.name: value[f.name] for f in fields(cls) if f.name in value})

    @property
    def run_id(self) -> str:
        digest = hashlib.sha256(
            f"{self.definition_id}\0{self.model_id}".encode()
        ).hexdigest()[:16]
        suffix = "latest" if self.latest else f"v{self.version}"
        return f"{self.frontend}-fft-{digest}-{suffix}"

    @property
    def app_name(self) -> str:
        return f"stitch-{self.run_id}"

    @property
    def versions_root(self) -> str:
        return fft_versions_root(self.model_id)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def env(self) -> dict[str, str]:
        return {
            "SPINDLE_FFT_POOL_APP_NAME": self.app_name,
            **{
                f"SPINDLE_FFT_POOL_{key.upper()}": str(
                    int(value) if isinstance(value, bool) else value
                )
                for key, value in self.as_dict().items()
                if value is not None
            },
        }


@dataclass(frozen=True)
class FFTPoolState:
    """Persisted Stitch control-plane coordinates for one FFT pool."""

    definition_id: str
    model_id: str
    latest: bool
    version: int
    frontend: str
    app_name: str
    run_id: str
    control_url: str
    inference_url: str
    start_id: str
    versions_root: str
    start_version: int = -1
    min_containers: int | None = None
    max_containers: int | None = None
    scaledown_window: int | None = None

    def __post_init__(self) -> None:
        if not self.control_url:
            raise ValueError("control_url must be non-empty")
        if not self.inference_url:
            raise ValueError("inference_url must be non-empty")
        if not self.start_id:
            raise ValueError("start_id must be non-empty")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FFTPoolState:
        return cls(
            definition_id=str(value["definition_id"]),
            model_id=str(value["model_id"]),
            latest=bool(value["latest"]),
            version=int(value["version"]),
            frontend=str(value.get("frontend", "spindle")),
            app_name=str(value["app_name"]),
            run_id=str(value["run_id"]),
            control_url=str(value["control_url"]).rstrip("/"),
            inference_url=str(value["inference_url"]).rstrip("/"),
            start_id=str(value["start_id"]),
            versions_root=str(value["versions_root"]),
            start_version=int(value.get("start_version", -1)),
            min_containers=(
                int(value["min_containers"])
                if value.get("min_containers") is not None
                else None
            ),
            max_containers=(
                int(value["max_containers"])
                if value.get("max_containers") is not None
                else None
            ),
            scaledown_window=(
                int(value["scaledown_window"])
                if value.get("scaledown_window") is not None
                else None
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_stitch_run_config(
    deployment: DeploymentConfig,
    spec: FFTPoolSpec,
    *,
    platform: Mapping[str, Any] | None = None,
    image: str | None = None,
) -> RunConfig:
    """Construct the immutable Stitch v0.2.1 RunConfig for one Spindle FFT pool."""
    if deployment.parameterization != "full":
        raise ValueError("Stitch FFT pool requires full parameterization")
    if spec.definition_id != deployment.definition_id:
        raise ValueError("pool does not match deployment")

    recipe = deployment.recipe
    resolved_platform: Mapping[str, Any] = (
        platform if platform is not None else cast(dict[str, Any], recipe.platform)
    )
    if any(key.startswith("SPINDLE_") for key in recipe.inference_env):
        raise ValueError("SPINDLE_ environment variables are managed by Spindle")

    storage: Mapping[str, str] = resolved_platform["storage"]
    volumes: dict[str, str] = {
        "/assets": str(storage["assets"]),
        "/bulletin": str(storage["bulletin"]),
    }
    engine = SGLangConfig(
        server_args=sglang_server_args_for_stitch(deployment),
        env={**SGLANG_ENV, **recipe.inference_env},
        pause_mode="in_place",
    )
    pool = build_pool_config(
        deployment,
        platform=resolved_platform,
        min_containers=spec.min_containers,
        max_containers=spec.max_containers,
        scaledown_window=spec.scaledown_window,
    )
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
        versions=spec.versions_root,
        engine=engine,
        pool=pool,
        clocks=clocks,
    )


def _pinned_publication(
    spec: FFTPoolSpec, *, bulletin_root: str = "/bulletin"
) -> dict[str, Any]:
    ref = VersionRef(spec.model_id, spec.version)
    board = FFTSnapshotBulletin(bulletin_root)
    try:
        return board.publication_payload(ref)
    except FileNotFoundError:
        return {
            "manifest": f"updates/{ref.identity}/model.safetensors.index.json",
            "path": f"updates/{ref.identity}",
            "version": spec.version,
            "base_version": spec.version - 1,
        }


def start_stitch_pool(
    control_url: str,
    *,
    spec: FFTPoolSpec,
    publication: dict[str, Any] | None = None,
    timeout: float = 60.0,
    client_factory: Callable[[str], StitchClient] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Start a Stitch FFT pool at base (-1) for latest/base pools, or at a pinned version."""
    client = (
        client_factory(control_url)
        if client_factory is not None
        else StitchClient(control_url, timeout=timeout)
    )
    if spec.latest or spec.version == 0:
        start_version = -1
        reply = client.start(-1)
    else:
        start_version = spec.version
        pub = publication if publication is not None else _pinned_publication(spec)
        reply = client.start(spec.version, publication=pub)
    if not isinstance(reply, dict):
        raise RuntimeError("Stitch Control /start returned a non-object response")
    if not reply.get("start_id") or not reply.get("inference_url"):
        raise RuntimeError(
            f"Stitch Control /start reply missing start_id or inference_url: {reply!r}"
        )
    return start_version, reply


async def pool_gateway(spec: FFTPoolSpec) -> str:
    return await stitch_pool_gateway(spec.app_name)


def deploy_pool(
    spec: FFTPoolSpec,
    *,
    config: DeploymentConfig | None = None,
    platform: dict[str, Any] | None = None,
    image: str | None = None,
    publication: dict[str, Any] | None = None,
) -> FFTPoolState:
    """Deploy (or reuse) a Stitch FFT run and start its Control service."""
    if config is None:
        saved = pool_config(spec.definition_id)
        if saved is None:
            raise ValueError(f"missing deployment config: {spec.definition_id}")
        result = provision_pool(saved, spec, platform or platform_from_env())
        if isinstance(result, FFTPoolState):
            return result
        if isinstance(result, Mapping):
            return FFTPoolState.from_dict(result)
        raise RuntimeError(f"unexpected FFT pool provision reply: {result!r}")

    resolved_platform: dict[str, Any] = (
        platform
        if platform is not None
        else cast(dict[str, Any], config.recipe.platform)
    )
    run_config = build_stitch_run_config(
        config, spec, platform=resolved_platform, image=image
    )
    started_at = time.time()
    environment = resolved_platform["modal"]["environment"]
    with modal_environment(environment):
        run = create_run(run_config)
    start_version, reply = start_stitch_pool(
        run.url, spec=spec, publication=publication
    )
    state = FFTPoolState(
        definition_id=spec.definition_id,
        model_id=spec.model_id,
        latest=spec.latest,
        version=spec.version,
        frontend=spec.frontend,
        app_name=run.app_name,
        run_id=run_config.run_id,
        control_url=run.url.rstrip("/"),
        inference_url=str(reply["inference_url"]).rstrip("/"),
        start_id=str(reply["start_id"]),
        versions_root=str(run_config.versions),
        start_version=start_version,
        min_containers=spec.min_containers,
        max_containers=spec.max_containers,
        scaledown_window=spec.scaledown_window,
    )
    StartupTimeline("sampler-pool", origin=started_at, labels=spec.as_dict()).mark(
        "pool_deployed"
    )
    return state


def stop_pool(spec: FFTPoolSpec) -> None:
    """Stop the Stitch FFT app and clear persisted control state."""
    stop_stitch_pool(spec.run_id)
