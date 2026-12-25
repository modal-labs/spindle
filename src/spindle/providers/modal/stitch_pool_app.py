"""A LoRA pool's Stitch app, constructed in the pool deployment subprocess."""

import os

import modal

from spindle.deployments import DeploymentConfig

from .deployment_apps import image_for
from .deployment_configs import POOL_CONFIG_ENV, platform_from_env
from .lora_pool import LoraPoolSpec
from .stitch_pool import build_engine_image, run_config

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

# Stitch builds its app from STITCH_RUN when it is imported.
from stitch.app import app  # noqa: E402, F401
