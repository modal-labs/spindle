"""Qwen4 serving with the checkpoint's FP4 K/V round trip."""

from .image_dependencies import QWEN4_TOKENIZER_PACKAGES, ignore_config_source
from .rollout_image import (
    CORE_SAMPLER_PACKAGES,
    SGLANG_IMAGE,
    runtime_image_08_0c95f1a,
    runtime_image_10_d05b595,
    runtime_image_for,
)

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


image_02_461c0b0 = (
    runtime_image_for(
        image=SGLANG_IMAGE,
        branch=SGLANG_BRANCH,
        revision="461c0b0ce3ce928c7f6c17b4594eec19af32c2a1",
        core_packages=CORE_SAMPLER_PACKAGES,
    )
    .pip_install(*QWEN4_TOKENIZER_PACKAGES)
    .add_local_python_source("spindle", ignore=ignore_config_source)
)


# Qwen4 serving with checkpoint FP4 K/V round trip plus SM100 multi-LoRA decode.
image_03_0c95f1a = runtime_image_08_0c95f1a.pip_install(
    *QWEN4_TOKENIZER_PACKAGES
).add_local_python_source("spindle", ignore=ignore_config_source)

# Qwen4 serving with DP-attention triton_v2 and lora_cutedsl support (sglang#128).
image_04_d05b595 = runtime_image_10_d05b595.pip_install(
    *QWEN4_TOKENIZER_PACKAGES
).add_local_python_source("spindle", ignore=ignore_config_source)
