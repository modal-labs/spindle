from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from argparse import Namespace
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from .data import ExpandedPrompt, ImagePrompt

_MEDIA_TOKEN_KEYS = ("image_token_id", "video_token_id", "audio_token_id")
_IMAGE_DATA_URL = re.compile(r"data:image/[^,\s]+,[A-Za-z0-9+/=]*(?:\.\.\.)?")


class TokenSpaceImages:
    """Expands image placeholders with the processor the trainer ranks use."""

    def __init__(
        self, args: Namespace, call: Callable[[Coroutine[Any, Any, Any]], Any]
    ) -> None:
        # Only trainer images with the token-space processor ship this module.
        from miles.backends.training_utils.data.token_space_media_process import (
            RolloutEngineProcessorArgs,
            build_trainer_processor,
        )

        engine_args = RolloutEngineProcessorArgs.from_sglang_config(
            args.sglang, hf_checkpoint=args.hf_checkpoint
        )
        # The trainer ranks own the GPUs; this copy decodes and resizes on CPU.
        process_config = {
            **json.loads(engine_args.mm_process_config_json),
            "image_decoder": "pil",
        }
        self._processor = build_trainer_processor(
            dataclasses.replace(
                engine_args,
                mm_process_config_json=json.dumps(process_config, sort_keys=True),
            ),
            mm_processor_worker_num=args.trainer_mm_processor_worker_num,
            mm_io_worker_num=args.trainer_mm_io_worker_num,
            device=torch.device("cpu"),
        ).core
        token_ids = self._processor.strategy.mm_token_expansion_params
        self.image_token_id: int = token_ids["image_token_id"]
        self.media_token_ids = frozenset(
            token_ids[key]
            for key in _MEDIA_TOKEN_KEYS
            if token_ids.get(key) is not None
        )
        self._call = call

    def expand(
        self, prompts: Sequence[ImagePrompt]
    ) -> list[ExpandedPrompt | ValueError]:
        return self._call(self._expand_all(prompts))

    async def _expand_all(
        self, prompts: Sequence[ImagePrompt]
    ) -> list[ExpandedPrompt | ValueError]:
        return await asyncio.gather(*(self._expand(prompt) for prompt in prompts))

    async def _expand(self, prompt: ImagePrompt) -> ExpandedPrompt | ValueError:
        try:
            return await self._processor.process(
                image_data=prompt.images,
                input_ids=prompt.tokens,
                image_device="cpu",
                package_output=_expanded_prompt,
            )
        except Exception as error:  # noqa: BLE001 - the trainer would fail on it too
            return ValueError(_IMAGE_DATA_URL.sub("<image>", str(error)))


def _expanded_prompt(output: Mapping[str, Any]) -> ExpandedPrompt:
    return ExpandedPrompt(
        tokens=np.asarray(output["input_ids"], dtype=np.int64).reshape(-1),
        image_token_counts=tuple(
            sum(end - start for start, end in spans) for spans in output["mm_spans"]
        ),
    )
