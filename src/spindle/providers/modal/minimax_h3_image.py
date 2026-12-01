import modal

from .image_dependencies import (
    CORE_PACKAGES,
    MEGATRON_RUNTIME_PACKAGES,
    STITCH_PACKAGE,
    ignore_config_source,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.10.0",
        "diffusers==0.43.0",
        "peft==0.18.1",
        "accelerate==1.13.0",
        *CORE_PACKAGES,
        *MEGATRON_RUNTIME_PACKAGES,
        STITCH_PACKAGE,
    )
    .run_commands(
        'python -c "from diffusers import MiniMaxH3Transformer3DModel; import peft"'
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
