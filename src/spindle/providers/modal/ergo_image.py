"""Amazon Ergo attention and shared-expert multi-LoRA images."""

import modal

from .image_dependencies import (
    CORE_PACKAGES,
    MEGATRON_RUNTIME_CHECK,
    MEGATRON_RUNTIME_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from .rollout_image import CORE_SAMPLER_PACKAGES

BASE_IMAGE = "radixark/miles:ergo@sha256:497f5cba3a8dc6151affa6cd80d9f6f8ff69db7a16798ebb5d4aa52a4b400ac0"
MILES_COMMIT = "d3e5d83ccdc71c419922e4481e66663fcd1a7b3b"
MILES_REPOSITORY = "https://github.com/modal-projects/miles.git"

runtime_image = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .env({"SGLANG_RUST_BUILD_MODE": "auto"})
)
# This SGLang serves its adapter endpoints only to callers with the admin key.
sampler_image = (
    runtime_image.pip_install(*CORE_SAMPLER_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE)
    .env({"SPINDLE_SGLANG_ADMIN_AUTH": "1"})
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
trainer_image = (
    runtime_image.env(
        {
            "PYTHONPATH": "/root/Megatron-LM:$PYTHONPATH",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "SPINDLE_MILES_API": "0.2",
        }
    )
    .pip_install(*CORE_PACKAGES, STITCH_PACKAGE, *MEGATRON_RUNTIME_PACKAGES)
    .run_commands(
        "rm -rf /root/miles && git init /root/miles"
        f" && git -C /root/miles fetch --depth=1 {MILES_REPOSITORY} {MILES_COMMIT}"
        f" && git -C /root/miles checkout --detach {MILES_COMMIT}",
        "pip install --no-deps --no-build-isolation -e /root/miles",
        MEGATRON_RUNTIME_CHECK,
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
