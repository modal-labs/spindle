"""Qwen4 text LoRA on the Miles v0.2.0 runtime."""

import modal

from .image_dependencies import (
    CORE_PACKAGES,
    MEGATRON_RUNTIME_CHECK,
    MEGATRON_RUNTIME_PACKAGES,
    QWEN4_TOKENIZER_PACKAGES,
    STITCH_PACKAGE,
    ignore_config_source,
)
from .miles_v020_image import BASE_IMAGE, MILES_RELEASE_COMMIT

MILES_REPOSITORY = "https://github.com/modal-projects/miles.git"
MILES_BRANCH = "codex/qwen4-lora"


def runtime_image(miles_commit: str, branch: str = MILES_BRANCH) -> modal.Image:
    return (
        modal.Image.from_registry(BASE_IMAGE)
        .entrypoint([])
        .env(
            {
                "LD_LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH",
                "PYTHONPATH": "/root/Megatron-LM:$PYTHONPATH",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "SPINDLE_MILES_API": "0.2",
            }
        )
        .pip_install(
            *CORE_PACKAGES,
            STITCH_PACKAGE,
            *MEGATRON_RUNTIME_PACKAGES,
            *QWEN4_TOKENIZER_PACKAGES,
        )
        .run_commands(
            f'test "$(git -C /root/miles rev-parse HEAD)" = "{MILES_RELEASE_COMMIT}"',
            f"git -C /root/miles fetch --depth=1 {MILES_REPOSITORY} {miles_commit}"
            f" && git -C /root/miles checkout -B {branch} FETCH_HEAD",
            MEGATRON_RUNTIME_CHECK,
        )
        .add_local_python_source("spindle", ignore=ignore_config_source)
    )


image_01_f700fd1 = runtime_image("f700fd14444d974247a5aba018bf2bd9fa4aaf6f")
