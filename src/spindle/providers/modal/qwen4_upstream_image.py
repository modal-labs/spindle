"""Pinned current-upstream runtime for Qwen4 backend comparisons."""

import modal

from .image_dependencies import STITCH_PACKAGE, TINKER_PACKAGE, ignore_config_source
from .rollout_image import CORE_SAMPLER_PACKAGES

SGLANG_REPOSITORY = "https://github.com/modal-projects/sglang.git"
SGLANG_BRANCH = "codex/qwen4-blackwell-upstream-20261208"
SGLANG_IMAGE = (
    "lmsysorg/sglang@sha256:"
    "2aaf49451ca80e4eb8f62a7e94486f65d13b8ccb71b8971e3f08193b669caafe"
)


def upstream_image_for(revision: str) -> modal.Image:
    return (
        modal.Image.from_registry(SGLANG_IMAGE)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/opt/spindle-sglang-current/python",
                "SGLANG_RUST_BUILD_MODE": "auto",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_MODULES_CACHE": "/tmp/huggingface/modules",
                "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
                "SGLANG_DISABLE_CUDNN_CHECK": "1",
                "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
            }
        )
        .run_commands(
            f"git clone --filter=blob:none --single-branch --branch {SGLANG_BRANCH}"
            f" {SGLANG_REPOSITORY} /opt/spindle-sglang-current"
            f" && git -C /opt/spindle-sglang-current checkout {revision}",
            "python -c 'from sglang.srt.mem_cache.rust_tree_core.extension import bindings; "
            "assert bindings.RustUnifiedTreeCoreBinding'",
        )
        .pip_install(*CORE_SAMPLER_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE)
        .add_local_python_source("spindle", ignore=ignore_config_source)
    )


image_01_6c7f35e = upstream_image_for("6c7f35e5b7c475fe8e2e12931d96e8409f7e4bbd")
