import modal

from .image_dependencies import (
    CORE_PACKAGES,
    MEGATRON_RUNTIME_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from .rollout_image import CORE_SAMPLER_PACKAGES, SGLANG_IMAGE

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

# The `sglang[diffusion]` extra without its PyYAML pin, which conflicts with Spindle's.
SGLANG_DIFFUSION_PACKAGES = (
    "addict==2.4.0",
    "av==16.1.0",
    "cache-dit==1.5.1",
    "cloudpickle==3.1.2",
    "diffusers==0.37.0",
    "imageio==2.36.0",
    "imageio-ffmpeg==0.5.1",
    "moviepy>=2.0.0",
    "msgpack",
    "opencv-python-headless==4.10.0.84",
    "runai_model_streamer>=0.15.7",
    "scikit-image==0.25.2",
    "st_attn==0.0.7",
    "vsa==0.0.4",
    "websockets",
)

# Upstream SGLang diffusion serves MiniMax-H3; H3 needs ffmpeg for its MP4 output.
sampler_image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .apt_install("git", "ffmpeg")
    .pip_install(
        *SGLANG_DIFFUSION_PACKAGES,
        *CORE_SAMPLER_PACKAGES,
        STITCH_PACKAGE,
        TINKER_PACKAGE,
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .run_commands(
        'python -c "from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline'
        ' import MiniMaxH3Pipeline; import tinker"'
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
