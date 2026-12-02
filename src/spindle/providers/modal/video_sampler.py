"""MiniMax-H3 sampler: SGLang diffusion as a Modal class in the inference app.

SGLang applies one LoRA adapter at a time, so each container serves one
request at a time and switches adapters between requests.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import modal
from stitch.types import VersionRef

from spindle.deployments import DeploymentConfig
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.video import video_requests, video_sequence

VIDEO_SAMPLER = "VideoSampler"
ADAPTER_NICKNAME = "adapter"
UNKNOWN_ADAPTER = object()


def add_video_sampler(
    app: modal.App,
    deployment: DeploymentConfig,
    *,
    image: modal.Image,
    gpu: str | list[str],
    volumes: dict[str, modal.Volume],
    secrets: list[modal.Secret],
) -> modal.Cls:
    recipe = deployment.recipe
    settings = deployment.inference_settings

    @app.cls(
        serialized=True,
        image=image,
        gpu=gpu,
        cpu=recipe.inference_cpu,
        memory=recipe.inference_memory_mib,
        volumes={**volumes},
        secrets=secrets,
        min_containers=recipe.inference_min_replicas,
        max_containers=recipe.inference_max_replicas,
        scaledown_window=recipe.inference_scaledown_window_s,
        startup_timeout=recipe.inference_startup_timeout_s,
        timeout=3600,
    )
    class VideoSampler:
        @modal.enter()
        def start(self) -> None:
            # SGLang is installed only in the sampler image.
            from sglang.multimodal_gen import DiffGenerator

            self.bulletin = SnapshotBulletin(
                "/bulletin", refresh=volumes["/bulletin"].reload
            )
            self.adapter: object = None
            self.generator = DiffGenerator.from_pretrained(
                model_path=deployment.asset_path,
                model_variant=settings["model_variant"],
                num_gpus=settings["num_gpus"],
            )

        @modal.method()
        async def sample(self, task: dict[str, Any]) -> dict[str, Any]:
            sequences, seconds = [], []
            with tempfile.TemporaryDirectory(prefix="spindle-video-") as scratch:
                requests = video_requests(
                    task["payload"], settings["model_variant"], Path(scratch)
                )
                start = time.perf_counter()
                await self._use_adapter(task)
                adapter_s = time.perf_counter() - start
                for request in requests:
                    start = time.perf_counter()
                    video = await asyncio.to_thread(self._generate, request)
                    seconds.append(round(time.perf_counter() - start, 2))
                    sequences.append(video_sequence(video))
            logging.getLogger(__name__).info(
                "video sample: adapter %.1f s, render %s s", adapter_s, seconds
            )
            return {"type": "sample", "sequences": sequences}

        def _generate(self, request: dict[str, Any]) -> bytes:
            result = self.generator.generate(sampling_params_kwargs=request)
            return Path(result.output_file_path).read_bytes()

        async def _use_adapter(self, task: dict[str, Any]) -> None:
            model_id = task.get("model_id")
            ref = (
                None
                if model_id is None
                else VersionRef(str(model_id), int(task["publish_version"]))
            )
            if ref == self.adapter:
                return
            # A switch that fails partway can leave some layers on either adapter.
            self.adapter = UNKNOWN_ADAPTER
            if ref is None:
                await asyncio.to_thread(self.generator.unmerge_lora_weights)
            else:
                await self.bulletin.refresh()
                path = await asyncio.to_thread(self.bulletin.resolve, ref)
                await asyncio.to_thread(
                    self.generator.set_lora,
                    ADAPTER_NICKNAME,
                    str(path),
                    merge_mode="dynamic",
                )
            self.adapter = ref

    return VideoSampler
