"""Standalone Loom trainer. The sampler runs in its own SGLang image."""

import modal

from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_CLIENT_PACKAGES,
    ignore_config_source,
)

# Loom v0.2.0
LOOM_COMMIT = "886af9e102d11e2e98704346499349dadd9bb59b"
LOOM_PACKAGE = f"loom @ git+https://github.com/modal-labs/loom.git@{LOOM_COMMIT}"
base_image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-base-ubuntu24.04", add_python="3.13")
    .apt_install("build-essential", "git")
    .env({"TORCHINDUCTOR_COMPILE_THREADS": "2", "SPINDLE_SOURCE_LOOM": LOOM_COMMIT})
    .pip_install(
        "torch==2.15.0+cu132",
        extra_index_url="https://download.pytorch.org/whl/cu132",
    )
    .pip_install(*CORE_PACKAGES, STITCH_PACKAGE, *TINKER_CLIENT_PACKAGES)
)
image = base_image.pip_install(LOOM_PACKAGE).add_local_python_source(
    "spindle", ignore=ignore_config_source
)
