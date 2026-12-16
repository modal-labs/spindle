"""Qwen4 serving with image inputs."""

from .image_dependencies import QWEN4_TOKENIZER_PACKAGES, ignore_config_source
from .rollout_image import CORE_SAMPLER_PACKAGES, SGLANG_IMAGE, runtime_image_for

SGLANG_BRANCH = "qwen4-ple-placeholder-ids"

image_01_fd07414 = (
    runtime_image_for(
        image=SGLANG_IMAGE,
        branch=SGLANG_BRANCH,
        revision="fd07414d21ace01c3b89251f929228e9722c41fc",
        core_packages=CORE_SAMPLER_PACKAGES,
    )
    .pip_install(*QWEN4_TOKENIZER_PACKAGES)
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
