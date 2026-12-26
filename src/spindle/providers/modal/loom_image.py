"""Standalone Loom trainer. The sampler runs in its own SGLang image."""

import modal

from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_CLIENT_PACKAGES,
    ignore_config_source,
)

# Loom v0.3.0
LOOM_COMMIT = "2ba83c622ff4e2a974a3745da0e0c1d602040573"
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

# Loom v0.4.0 + PR #166 (rank-local streaming weight and LoRA iterators)
LOOM_V040_EXPORT_COMMIT = "48fe0169fcfc438ded5f271643d7ddee70e48091"
LOOM_V040_EXPORT_PACKAGE = (
    f"loom @ git+https://github.com/modal-labs/loom.git@{LOOM_V040_EXPORT_COMMIT}"
)
MILES_GPU_DELTA_COMMIT = "d1d88712d0d4390d58357aa516b36006e2e0f352"
MILES_GPU_DELTA_PACKAGE = (
    "miles-gpu-delta @ git+https://github.com/modal-projects/miles.git"
    f"@{MILES_GPU_DELTA_COMMIT}#subdirectory=packages/miles-gpu-delta"
)
image_v040_export = (
    base_image.env({"SPINDLE_SOURCE_LOOM": LOOM_V040_EXPORT_COMMIT})
    .pip_install(LOOM_V040_EXPORT_PACKAGE, MILES_GPU_DELTA_PACKAGE)
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
