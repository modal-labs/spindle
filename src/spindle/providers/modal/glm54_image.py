import modal

from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from .loom_image import base_image
from .rollout_image import SGLANG_REPOSITORY

LOOM_COMMIT = "8a8f5ea919f218ecaf54efd27e239d4ad7f49e4b"
SGLANG_COMMIT = "526700c1027630ead801e06089fbd5abee76521f"
BASE_IMAGE = "lmsysorg/sglang:v1.0.1@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850"
FLASHINFER = "0.7.8"
SAMPLER_PACKAGES = (
    *(p for p in CORE_PACKAGES if not p.startswith("opentelemetry-")),
    "opentelemetry-sdk==1.46.2",
    "opentelemetry-exporter-otlp-proto-http==1.46.2",
    "pyyaml<6.0.4",  # aisim in the upstream image requires this upper bound.
)

trainer_image = (
    base_image.env({"SPINDLE_SOURCE_LOOM": LOOM_COMMIT})
    .pip_install(f"loom @ git+https://github.com/modal-labs/loom.git@{LOOM_COMMIT}")
    .add_local_python_source("spindle", ignore=ignore_config_source)
)

sampler_image = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .run_commands(
        "python -m pip install --no-cache-dir --no-deps"
        f" flashinfer-python=={FLASHINFER} nvidia-cudnn-frontend==1.35.1"
        " nvidia-nccl-cu13==2.30.7 pillow==11.3.0",
        "python -m pip install --no-cache-dir --no-deps"
        f" --index-url https://flashinfer.ai/whl flashinfer-cubin=={FLASHINFER}",
        "python -m pip install --no-cache-dir"
        f" --index-url https://flashinfer.ai/whl/cu134 flashinfer-jit-cache=={FLASHINFER}",
    )
    .env({"FLASHINFER_VERSION": FLASHINFER})
    .run_commands(
        "cd /sgl-workspace/sglang"
        f" && git fetch --depth=1 --no-tags {SGLANG_REPOSITORY} {SGLANG_COMMIT}"
        f" && git checkout --detach -f {SGLANG_COMMIT}"
        " && python -m pip install --no-cache-dir 'setuptools-scm>=8.0'"
        " && SGLANG_BUILD_RUST_EXTS=none"
        f" SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=1.0.1.dev0+g{SGLANG_COMMIT[:9]}"
        " python -m pip install --no-cache-dir --no-build-isolation --no-deps -e 'python[all]'"
    )
    .pip_install(*SAMPLER_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE)
    .env(
        {
            "SPINDLE_SGLANG_ADMIN_AUTH": "1",
            "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
            "SGLANG_DISABLE_CUDNN_CHECK": "1",
            "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
            "SGLANG_REQUIRED_PLUGINS": "",
        }
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
