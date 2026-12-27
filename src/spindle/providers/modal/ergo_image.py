"""Amazon Ergo attention and shared-expert multi-LoRA images."""

import modal

from .image_dependencies import (
    CORE_PACKAGES,
    MEGATRON_RUNTIME_CHECK,
    MEGATRON_RUNTIME_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from .rollout_image import CORE_SAMPLER_PACKAGES

BASE_IMAGE = "radixark/miles:ergo@sha256:497f5cba3a8dc6151affa6cd80d9f6f8ff69db7a16798ebb5d4aa52a4b400ac0"
MILES_COMMIT = "fef0326b340f830c40fc43725dd8627483f27849"
MILES_REPOSITORY = "https://github.com/modal-projects/miles.git"

runtime_image = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .env({"SGLANG_RUST_BUILD_MODE": "auto"})
)
# This SGLang serves its adapter endpoints only to callers with the admin key.
sampler_runtime_image = runtime_image.pip_install(
    *CORE_SAMPLER_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE
).env({"SPINDLE_SGLANG_ADMIN_AUTH": "1"})
sampler_image = sampler_runtime_image.add_local_python_source(
    "spindle", ignore=ignore_config_source
)
# Loom stacks independent Q, K and V factors. Only a shared A needs repeating.
loom_sampler_image = sampler_runtime_image.run_commands(
    '''patch --fuzz=0 -d /sgl-workspace/sglang/python -p1 <<'PATCH'
--- a/sglang/srt/lora/lora.py
+++ b/sglang/srt/lora/lora.py
@@ -237,7 +237,4 @@
-    @staticmethod
-    def _normalize_packed_wqkv(weights: Dict[str, torch.Tensor]):
-        """Ergo trains its packed [q|k|v] projection with one lora_A; the QKV
-        kernel reads one A block per q/k/v slice."""
+    def _normalize_packed_wqkv(self, weights: Dict[str, torch.Tensor]):
         for name, weight in weights.items():
-            if ".wqkv.lora_A." in name:
+            if ".wqkv.lora_A." in name and weight.shape[0] == self.config.r:
                 weights[name] = weight.repeat(3, 1)
PATCH'''
).add_local_python_source("spindle", ignore=ignore_config_source)
trainer_image = (
    runtime_image.env(
        {
            "PYTHONPATH": "/root/Megatron-LM:$PYTHONPATH",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "SPINDLE_MILES_API": "0.2",
        }
    )
    .pip_install(*CORE_PACKAGES, STITCH_PACKAGE, *MEGATRON_RUNTIME_PACKAGES)
    .run_commands(
        "rm -rf /root/miles && git init /root/miles"
        f" && git -C /root/miles fetch --depth=1 {MILES_REPOSITORY} {MILES_COMMIT}"
        f" && git -C /root/miles checkout --detach {MILES_COMMIT}",
        "pip install --no-deps --no-build-isolation -e /root/miles",
        MEGATRON_RUNTIME_CHECK,
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)
