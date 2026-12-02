"""MiniMax-H3 sampler: SGLang diffusion as a Modal class in the inference app.

SGLang applies one LoRA adapter at a time, so each container serves one
request at a time and switches adapters between requests. The class has
`inference_max_replicas` slots of one container each, and the frontend sends
every request for an adapter version to the same slot.
"""

import asyncio
import base64
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any, cast

import modal
from stitch.types import VersionRef

from spindle.backends.deployment import H3_FAMILY_FOLDERS
from spindle.deployments import DeploymentConfig
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.video import (
    is_large_video,
    sampler_slot,
    video_requests,
    video_sequence,
)

VIDEO_SAMPLER = "VideoSampler"
WARM_UP_PROMPT = json.dumps(
    {
        "prompt": "A grey square.",
        "duration_seconds": 4,
        "short_edge": 256,
        "num_inference_steps": 2,
    }
).encode()
ADAPTER_NICKNAME = "adapter"
UNKNOWN_ADAPTER = object()


def video_sampler_for(
    definition: DeploymentConfig, task: dict[str, Any]
) -> modal.cls.Obj:
    """The sampler container for this request: its adapter's slot, at its size."""
    recipe = definition.recipe
    sampler = modal.Cls.from_name(
        definition.inference_app_name,
        VIDEO_SAMPLER,
        environment_name=cast(dict[str, Any], recipe.platform)["modal"]["environment"],
    )
    large_gpus = definition.inference_settings["large_gpus"]
    if large_gpus and is_large_video(task["payload"]):
        gpu = recipe.inference_gpu
        sampler = sampler.with_options(
            gpu=f"{gpu}:{large_gpus}"
            if isinstance(gpu, str)
            else [f"{name}:{large_gpus}" for name in gpu]
        )
    slot = sampler_slot(
        task.get("model_id"), task.get("publish_version"), recipe.inference_max_replicas
    )
    return sampler(slot=slot)


def write_zero_adapter(path: Path, hidden: int) -> None:
    """A rank-1 PEFT adapter whose update is zero, on one attention projection."""
    # torch is installed only in the sampler image, not the frontend's.
    import torch
    from safetensors.torch import save_file

    path.mkdir()
    module = "transformer_blocks.0.attn.to_out.0"
    save_file(
        {
            f"{module}.lora_A.weight": torch.zeros(1, hidden, dtype=torch.bfloat16),
            f"{module}.lora_B.weight": torch.zeros(hidden, 1, dtype=torch.bfloat16),
        },
        str(path / "adapter_model.safetensors"),
    )
    (path / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": "LORA", "r": 1, "lora_alpha": 1, "target_modules": [module]}
        )
    )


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
        # Each slot is one container; the frontend spreads adapters over the slots.
        max_containers=1,
        scaledown_window=recipe.inference_scaledown_window_s,
        startup_timeout=recipe.inference_startup_timeout_s,
        timeout=3600,
        # Restoring the loaded, warmed-up GPU state skips the weight load and warm-up,
        # but a snapshot is made per slot, GPU worker type and deploy.
        enable_memory_snapshot=settings["gpu_snapshot"],
        experimental_options={"enable_gpu_snapshot": True}
        if settings["gpu_snapshot"]
        else {},
    )
    class VideoSampler:
        slot: int = modal.parameter(default=0)

        @modal.enter(snap=settings["gpu_snapshot"])
        def start(self) -> None:
            # SGLang and torch are installed only in the sampler image.
            import torch
            from sglang.multimodal_gen import DiffGenerator

            self.bulletin = SnapshotBulletin(
                "/bulletin", refresh=volumes["/bulletin"].reload
            )
            self.adapter: object = None
            # One class serves both sizes: large requests use a variant with more GPUs.
            gpus = torch.cuda.device_count()
            start = time.perf_counter()
            self.generator = DiffGenerator.from_pretrained(
                model_path=deployment.asset_path,
                model_variant=settings["model_variant"],
                num_gpus=gpus,
                **({"ulysses_degree": gpus} if gpus > 1 else {}),
            )
            loaded = time.perf_counter()
            self._warm_up()
            logging.getLogger(__name__).info(
                "video sampler: loaded in %.1f s, warmed up in %.1f s",
                loaded - start,
                time.perf_counter() - loaded,
            )

        def _warm_up(self) -> None:
            """Pay the first render's setup and SGLang's LoRA layer conversion before serving."""
            # PIL is installed only in the sampler image.
            from PIL import Image

            folder = H3_FAMILY_FOLDERS[settings["model_variant"]]
            config = Path(deployment.asset_path, folder, "transformer", "config.json")
            hidden = json.loads(config.read_text())["hidden_size"]
            with tempfile.TemporaryDirectory(prefix="spindle-warmup-") as scratch:
                adapter = Path(scratch, "adapter")
                write_zero_adapter(adapter, hidden)
                self.generator.set_lora(
                    ADAPTER_NICKNAME, str(adapter), merge_mode="dynamic"
                )
                self.generator.unmerge_lora_weights()
                image = Path(scratch, "reference.png")
                Image.new("RGB", (256, 256), (128, 128, 128)).save(image)
                payload = {
                    "prompt": {
                        "chunks": [
                            {
                                "type": "image",
                                "format": "png",
                                "data": base64.b64encode(image.read_bytes()).decode(),
                            },
                            {"type": "encoded_text", "tokens": list(WARM_UP_PROMPT)},
                        ]
                    }
                }
                for request in video_requests(
                    payload, settings["model_variant"], Path(scratch)
                ):
                    self._generate(request)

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
