"""Isolated Inkling-2-Mini runtime; existing model images stay frozen."""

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

BASE_IMAGE = "radixark/miles:inkling-2-mini@sha256:fd701e76034c497b2c9d14fed51dc54c7f98a75daf4b8ba32a03cfc69990fb17"
MILES_COMMIT = "c0bec74005c65ae018b77374b27145f45c48d30d"
SGLANG_COMMIT = "4625c4486274e6dc046d42e0510d9dfaf5580b40"

runtime = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .env({"SGLANG_RUST_BUILD_MODE": "auto"})
    .run_commands(
        "git -C /sgl-workspace/sglang fetch --depth=1 https://github.com/sgl-project/sglang.git "
        + SGLANG_COMMIT,
        "git -C /sgl-workspace/sglang checkout --detach --force " + SGLANG_COMMIT,
        "pip install --no-deps -e /sgl-workspace/sglang/python",
    )
)
sampler_runtime_image = runtime.pip_install(
    *CORE_SAMPLER_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE
)
sampler_image = sampler_runtime_image.add_local_python_source(
    "spindle", ignore=ignore_config_source
)
authenticated_sampler_image = sampler_runtime_image.env(
    {"SPINDLE_SGLANG_ADMIN_AUTH": "1"}
).add_local_python_source("spindle", ignore=ignore_config_source)
trainer_runtime_image = (
    runtime.env(
        {
            # Keep the pinned telemetry API ahead of Modal-injected dependencies.
            "PYTHONPATH": "/root/Megatron-LM:/opt/sglang/lib/python3.12/site-packages:$PYTHONPATH",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "SPINDLE_MILES_API": "0.2",
        }
    )
    .pip_install(*CORE_PACKAGES, STITCH_PACKAGE, *MEGATRON_RUNTIME_PACKAGES)
    .run_commands(
        "rm -rf /root/miles && git init /root/miles"
        " && git -C /root/miles fetch --depth=1 https://github.com/modal-projects/miles.git "
        + MILES_COMMIT
        + " && git -C /root/miles checkout --detach "
        + MILES_COMMIT,
        "pip install --no-deps --no-build-isolation -e /root/miles",
        MEGATRON_RUNTIME_CHECK,
    )
)
trainer_image = trainer_runtime_image.add_local_python_source(
    "spindle", ignore=ignore_config_source
)
