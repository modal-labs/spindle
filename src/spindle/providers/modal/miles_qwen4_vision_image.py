"""Qwen4 LoRA on image inputs on the Miles v0.2.0 runtime."""

from . import miles_qwen4_image

MILES_REPOSITORY = miles_qwen4_image.MILES_REPOSITORY
MILES_BRANCH = "qwen4-vision-lora"

image_01_6c5c04b = miles_qwen4_image.runtime_image(
    "6c5c04b4ab0d878b44a8f13c64b4d8eb29eb9b73", branch=MILES_BRANCH
)
