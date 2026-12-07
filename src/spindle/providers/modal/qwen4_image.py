"""Qwen4 serving with the checkpoint's FP4 K/V round trip."""

from .image_dependencies import QWEN4_TOKENIZER_PACKAGES, ignore_config_source
from .rollout_image import CORE_SAMPLER_PACKAGES, SGLANG_IMAGE, runtime_image_for

SGLANG_REPOSITORY = "https://github.com/modal-projects/sglang.git"
SGLANG_BRANCH = "codex/qwen4-serving"

image_01_d89d45e = (
    runtime_image_for(
        image=SGLANG_IMAGE,
        branch=SGLANG_BRANCH,
        revision="d89d45ecf804f8073e4bd8fe9e156ac8cd324bad",
        core_packages=CORE_SAMPLER_PACKAGES,
    )
    .pip_install(*QWEN4_TOKENIZER_PACKAGES)
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
