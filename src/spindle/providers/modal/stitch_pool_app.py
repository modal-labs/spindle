"""A LoRA pool's Stitch app, constructed in the pool deployment subprocess."""

import os
from collections.abc import Callable

import modal

from spindle.deployments import DeploymentConfig
from spindle.patching import same_signature

from .deployment_apps import assets_volume, image_for
from .deployment_configs import POOL_CONFIG_ENV, platform_from_env
from .lora_pool import LoraPoolSpec
from .stitch_pool import build_engine_image, run_config


def _server_with_assets[**P, R](
    server: Callable[P, R], assets: modal.Volume
) -> Callable[P, R]:
    @same_signature(server)
    def with_assets(*args: P.args, **options: P.kwargs) -> R:
        volumes = options["volumes"]
        if not isinstance(volumes, dict) or "/assets" not in volumes:
            raise RuntimeError("Stitch did not declare the expected /assets mount")
        volumes["/assets"] = assets
        return server(*args, **options)

    return with_assets


deployment = DeploymentConfig.model_validate_json(os.environ[POOL_CONFIG_ENV])
platform = platform_from_env()
image_id = build_engine_image(
    image_for("sglang", deployment.recipe.inference_image),
    modal.App.lookup(
        platform["frontend"], environment_name=platform["modal"]["environment"]
    ),
)
os.environ["STITCH_RUN"] = run_config(
    deployment,
    LoraPoolSpec(deployment.definition_id, platform["frontend"]),
    platform,
    image_id,
).to_json()

# Stitch 0.1.3 accepts only volume names and binds the server mounts during import.
environment = platform["storage"].get("assets_environment")
server = modal.App.server
try:
    if environment and environment != platform["modal"]["environment"]:
        modal.App.server = _server_with_assets(server, assets_volume(platform))
    from stitch.app import app  # noqa: F401
finally:
    modal.App.server = server
