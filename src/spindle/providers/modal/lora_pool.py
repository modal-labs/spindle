from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import modal
from stitch import stop_run

from spindle.deployments import DeploymentConfig, lora_run_id
from spindle.startup_timing import StartupTimeline
from spindle.version import deployment_tag
from spindle.weight_sync.modal_flash import ModalFlashPool

from .app_tags import app_tags
from .deployment_configs import (
    PLATFORM_ENV,
    POOL_CONFIG_ENV,
    platform_from_env,
    pool_config,
    provision_pool,
)


@dataclass(frozen=True)
class LoraPoolSpec:
    definition_id: str
    frontend: str = "spindle"
    # Configs from releases before Stitch 0.1 keep the pools their inference app deploys.
    stitch: bool = True

    def __post_init__(self) -> None:
        if Path(self.definition_id).name != self.definition_id:
            raise ValueError(f"invalid definition id: {self.definition_id!r}")

    @classmethod
    def of(cls, deployment: DeploymentConfig, frontend: str) -> LoraPoolSpec:
        return cls(deployment.definition_id, frontend, deployment.stitch_lora_pool)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LoraPoolSpec:
        return cls(
            definition_id=str(value["definition_id"]),
            frontend=str(value.get("frontend", "spindle")),
            stitch=bool(value.get("stitch", False)),
        )

    @property
    def run_id(self) -> str:
        """The Stitch run, and the name of a pool from before Stitch 0.1."""
        return lora_run_id(self.frontend, self.definition_id)

    @property
    def app_name(self) -> str:
        return f"stitch-{self.run_id}" if self.stitch else self.run_id

    @property
    def server_name(self) -> str:
        return "EnginePool" if self.stitch else "Server"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def servers(self) -> ModalFlashPool:
        return ModalFlashPool(self.app_name, self.server_name)


async def pool_gateway(spec: LoraPoolSpec) -> str:
    return await spec.servers().gateway_url_async()


def ensure_pool(spec: LoraPoolSpec) -> str:
    """The pool's gateway, deploying the pool through its inference app if missing."""
    try:
        return spec.servers().gateway_url()
    except modal.exception.NotFoundError:
        pass
    config = pool_config(spec.definition_id)
    if config is None:
        raise ValueError(f"missing deployment config: {spec.definition_id}")
    return provision_pool(config, spec, platform_from_env())


def deploy_pool(
    spec: LoraPoolSpec,
    config: DeploymentConfig,
    platform: dict[str, Any],
    *,
    capture_output: bool = False,
) -> None:
    """Deploy the pool's Stitch app, replacing its settings if it already runs."""
    if not spec.stitch:
        raise RuntimeError(
            f"{spec.app_name} was requested by a frontend that is still being "
            "upgraded. Finish `spindle deploy`, then retry."
        )
    command = [
        sys.executable,
        "-m",
        "modal",
        "deploy",
        "-m",
        "spindle.providers.modal.stitch_pool_app",
        "--name",
        spec.app_name,
        "--tag",
        deployment_tag(),
    ]
    environment = platform["modal"]["environment"]
    if environment:
        command.extend(["--env", environment])
    started = time.time()
    subprocess.run(
        command,
        env={
            **os.environ,
            POOL_CONFIG_ENV: config.model_dump_json(),
            PLATFORM_ENV: json.dumps(platform),
        },
        check=True,
        capture_output=capture_output,
        text=True,
    )
    # Stitch builds its app without tags.
    modal.App.lookup(spec.app_name, environment_name=environment).set_tags(
        app_tags("inference", model=config.recipe.model, framework="sglang")
    )
    StartupTimeline("sampler-pool", origin=started, labels=spec.as_dict()).mark(
        "pool_deployed"
    )


def stop_pool(spec: LoraPoolSpec, environment: str | None = None) -> None:
    if spec.stitch:
        stop_run(spec.run_id, environment=environment)
        return
    modal_cli = shutil.which("modal")
    if modal_cli is None:
        raise RuntimeError("modal CLI is unavailable")
    command = [modal_cli, "app", "stop", "-y", spec.app_name]
    environment = environment or os.environ.get("MODAL_ENVIRONMENT")
    if environment:
        command.extend(["--env", environment])
    result = subprocess.run(command, capture_output=True, text=True)
    already_stopped = result.returncode == 1 and any(
        line.strip().startswith("App is already stopped.")
        for line in (result.stdout + "\n" + result.stderr).splitlines()
    )
    if not already_stopped:
        result.check_returncode()
