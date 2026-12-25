"""Standalone Loom trainer. The sampler runs in its own SGLang image."""

import modal

from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_CLIENT_PACKAGES,
    ignore_config_source,
)

# Loom v0.3.4
LOOM_COMMIT = "90f133d2d9f53e866a5d8adb9c32f7d42040705e"
LOOM_PACKAGE = f"loom @ git+https://github.com/modal-labs/loom.git@{LOOM_COMMIT}"


def _base_image(platform: str | None = None) -> modal.Image:
    return (
        modal.Image.from_registry(
            "nvidia/cuda:13.2.0-base-ubuntu24.04", add_python="3.13", platform=platform
        )
        .apt_install("build-essential", "git")
        .env({"TORCHINDUCTOR_COMPILE_THREADS": "2", "SPINDLE_SOURCE_LOOM": LOOM_COMMIT})
        .pip_install(
            "torch==2.15.0+cu132",
            extra_index_url="https://download.pytorch.org/whl/cu132",
        )
        .pip_install(*CORE_PACKAGES, STITCH_PACKAGE, *TINKER_CLIENT_PACKAGES)
    )


def _trainer_image(base: modal.Image) -> modal.Image:
    return base.pip_install(LOOM_PACKAGE).add_local_python_source(
        "spindle", ignore=ignore_config_source
    )


base_image = _base_image()
image = _trainer_image(base_image)
arm64_image = _trainer_image(_base_image("linux/arm64"))
