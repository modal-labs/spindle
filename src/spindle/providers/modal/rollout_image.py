import modal

from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)

SGLANG_IMAGE = "lmsysorg/sglang:v0.5.23"
SGLANG_REPOSITORY = "https://github.com/modal-projects/sglang.git"
SGLANG_BRANCH = "spindle-sglang-v0.5.23"
# v0.5.23 bundles OpenTelemetry 1.45.2, which its Google API Core needs.
CORE_SAMPLER_PACKAGES = (
    *(p for p in CORE_PACKAGES if not p.startswith("opentelemetry-")),
    "opentelemetry-sdk==1.45.2",
    "opentelemetry-exporter-otlp-proto-http==1.45.2",
)


# Editing this rebuilds every image below; add a new builder instead.
def runtime_image_for(*, image: str, branch: str, revision: str, core_packages):
    """Build a matched SGLang image/source pair, including the fork's Rust binding."""
    return (
        modal.Image.from_registry(image)
        .entrypoint([])
        .apt_install("git")
        # The base image sets `never`, which loads its bundled binding and ignores
        # the Rust sources copied below.
        .env({"SGLANG_RUST_BUILD_MODE": "auto"})
        .run_commands(
            "rm -rf /tmp/spindle-sglang-overlay"
            f" && git clone --filter=blob:none --single-branch --branch {branch}"
            f" {SGLANG_REPOSITORY} /tmp/spindle-sglang-overlay"
            f" && git -C /tmp/spindle-sglang-overlay checkout {revision}",
            "cp -a /tmp/spindle-sglang-overlay/python/. /sgl-workspace/sglang/python/"
            " && rm -rf /sgl-workspace/sglang/rust"
            " && cp -a /tmp/spindle-sglang-overlay/rust /sgl-workspace/sglang/rust"
            " && rm -rf /tmp/spindle-sglang-overlay",
            # Bundle the fork's radix-tree binding so samplers load it in never mode.
            "python -c 'from sglang.srt.mem_cache.rust_tree_core.extension import bindings; "
            'assert hasattr(bindings.RustUnifiedTreeCoreBinding, "routing_snapshot_delta"); '
            "import pathlib, shutil; "
            'shutil.copy(bindings.__file__, "/sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/" '
            "+ pathlib.Path(bindings.__file__).name)'"
            " && rm -rf /root/.cache/sglang/rust_extensions",
            "SGLANG_RUST_BUILD_MODE=never python -c 'from sglang.srt.mem_cache.rust_tree_core.extension import bindings; "
            'assert hasattr(bindings.RustUnifiedTreeCoreBinding, "routing_snapshot_delta")\'',
        )
        .env({"SGLANG_RUST_BUILD_MODE": "never"})
        .pip_install(*core_packages, STITCH_PACKAGE, TINKER_PACKAGE)
        .pip_install("huggingface-hub")
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_MODULES_CACHE": "/tmp/huggingface/modules",
                "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
                "SGLANG_DISABLE_CUDNN_CHECK": "1",
                "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
            }
        )
    )


# Fork commits in ancestry order, each a descendant of the one before. Append new commits; never edit an entry.
runtime_image_01_c4182b2 = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="c4182b22139a5730c9f18907cc0b178a305bb0f1",
    core_packages=CORE_SAMPLER_PACKAGES,
)
image_01_c4182b2 = runtime_image_01_c4182b2.add_local_python_source(
    "spindle", ignore=ignore_config_source
)

# Canonical GDN adapters use the merged target aliases.
image_03_e003cf9 = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="e003cf90c44c78249ce4ed3db3cf2f768af724a8",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)


# Exact top-k replay capture in mixed speculative sampling/scoring batches.
image_04_3db151a = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="3db151a2820de088b278b79d016617e1886ef0da",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)

# DSPARK draft metadata stays on CUDA graphs (upstream sgl-project/sglang#46891).
image_05_a1e4ba6 = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="a1e4ba6ea335223e909e19c851c7ec4fa86c2eeb",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)

# NemotronH captures hybrid prefill CUDA graphs on SM100 with --cuda-graph-backend-prefill breakable,
# plus B200 Triton configs for the virtual-expert MoE LoRA stages.
image_06_3bcc277 = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="3bcc277ad3483d667c553c72c22a1c8727248641",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)

# trtllm_mla merges chunked-prefix prefill with natural-log LSEs.
image_07_bd07e3b = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="bd07e3bfc48fa3dc13d86cd8513c67681f6fa3d5",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)

# Automatic SM100 multi-LoRA decode in triton_v2 and lora_cutedsl (sglang#127) plus Qwen4 serving (sglang#120).
runtime_image_08_0c95f1a = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="0c95f1adecf9f06d77589b59bee9f5cbdcf08c39",
    core_packages=CORE_SAMPLER_PACKAGES,
)
image_08_0c95f1a = runtime_image_08_0c95f1a.add_local_python_source(
    "spindle", ignore=ignore_config_source
)

# Adapters loaded without an expert range, as under MXFP4 experts, release their file mapping.
image_09_8426953 = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="8426953691138b948101e05762379d0584eefaa3",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)

# LoRA serving for text-only Qwen3.5 checkpoints (Qwen3_5ForCausalLM).
image_10_6ce41f3 = runtime_image_for(
    image=SGLANG_IMAGE,
    branch=SGLANG_BRANCH,
    revision="6ce41f3248f053ae64bc066eeeca30a87ea56dc6",
    core_packages=CORE_SAMPLER_PACKAGES,
).add_local_python_source("spindle", ignore=ignore_config_source)

# Stitch v0.2.1 SGLang image (BPXZ0002 delta LoRA + miles-gpu-delta FFT receiver).
STITCH_SGLANG_BASE_IMAGE = "radixark/miles:dev-202612232026"
STITCH_SGLANG_BRANCH = "stitch"
STITCH_SGLANG_REVISION = "47eee0fb83b5edfdc90cde152f218750f07f06b3"
image_11_stitch_v101 = (
    modal.Image.from_registry(STITCH_SGLANG_BASE_IMAGE)
    .entrypoint([])
    .apt_install("git")
    .run_commands(
        "rm -rf /tmp/stitch-sglang-overlay"
        f" && git clone --filter=blob:none --single-branch --branch {STITCH_SGLANG_BRANCH}"
        f" {SGLANG_REPOSITORY} /tmp/stitch-sglang-overlay"
        f" && git -C /tmp/stitch-sglang-overlay checkout {STITCH_SGLANG_REVISION}"
        " && cp -a /tmp/stitch-sglang-overlay/python/sglang/. /sgl-workspace/sglang/python/sglang/"
        " && rm -rf /tmp/stitch-sglang-overlay",
    )
    .pip_install(*CORE_SAMPLER_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE)
    .pip_install("huggingface-hub")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_MODULES_CACHE": "/tmp/huggingface/modules",
            "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
            "SGLANG_DISABLE_CUDNN_CHECK": "1",
            "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
        }
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
