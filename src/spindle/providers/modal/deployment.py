import os

import modal
import modal.config

APP_NAME_ENV = "SPINDLE_APP_NAME"


FORWARDED_DEPLOYMENT_ENVS = (
    APP_NAME_ENV,
    "SPINDLE_TORCH_PROFILE_STEP",
    "SPINDLE_TORCH_PROFILE_DIR",
    "SPINDLE_TORCH_PROFILE_RANKS",
    "SPINDLE_TORCH_PROFILE_SHAPES",
    "SPINDLE_TORCH_PROFILE_MEMORY",
    "SPINDLE_REQUEST_TIMING",
    "SPINDLE_HOST_SYNC_PATCHES",
)


def trainer_deployment_env() -> dict[str, str]:
    return {
        name: value
        for name in FORWARDED_DEPLOYMENT_ENVS
        if (value := os.environ.get(name)) is not None
    }


def image_builder_env() -> dict[str, str]:
    """Pin the deploying client's image builder; containers don't read ~/.modal.toml."""
    version = modal.config.config.get("image_builder_version")
    return {"MODAL_IMAGE_BUILDER_VERSION": version} if version else {}
