"""Qwen4 text LoRA with fused Blackwell decode kernels."""

from .image_dependencies import QWEN4_TOKENIZER_PACKAGES, ignore_config_source
from .rollout_image import CORE_SAMPLER_PACKAGES, SGLANG_IMAGE, runtime_image_for

SGLANG_REPOSITORY = "https://github.com/modal-projects/sglang.git"
SGLANG_BRANCH = "codex/qwen4-blackwell-compare"

image_01_9a3e3f7 = (
    runtime_image_for(
        image=SGLANG_IMAGE,
        branch=SGLANG_BRANCH,
        revision="9a3e3f766e6accb08c39962137d0c63205a11130",
        core_packages=CORE_SAMPLER_PACKAGES,
    )
    .pip_install(*QWEN4_TOKENIZER_PACKAGES)
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
