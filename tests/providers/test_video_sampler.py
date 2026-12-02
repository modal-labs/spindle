import asyncio
from pathlib import Path

import modal
import pytest
from stitch.types import VersionRef

from spindle.deployments import DeploymentConfig, config_path, load
from spindle.providers.modal.video_sampler import add_video_sampler


class Generator:
    def __init__(self) -> None:
        self.calls: list[str | None] = []
        self.fail = False

    def set_lora(self, nickname: str, path: str, *, merge_mode: str) -> None:
        self.calls.append(Path(path).name)
        if self.fail:
            raise RuntimeError("CUDA out of memory")

    def unmerge_lora_weights(self) -> None:
        self.calls.append(None)


class Bulletin:
    async def refresh(self) -> None:
        pass

    def resolve(self, ref: VersionRef) -> Path:
        return Path(f"/bulletin/{ref.run_id}/{ref.version}")


def task(version: int | None) -> dict:
    return {"model_id": None if version is None else "run", "publish_version": version}


def test_a_failed_adapter_switch_is_redone_for_the_previous_adapter() -> None:
    deployment = DeploymentConfig.create(load(config_path("minimax-h3-ref2va-lora")))
    video_sampler = add_video_sampler(
        modal.App("video-sampler-test"),
        deployment,
        image=modal.Image.debian_slim(),
        gpu="H200",
        volumes={"/bulletin": modal.Volume.from_name("bulletin")},
        secrets=[],
    )
    video = video_sampler._get_user_cls()()
    video.generator, video.bulletin, video.adapter = Generator(), Bulletin(), None
    asyncio.run(video._use_adapter(task(1)))
    asyncio.run(video._use_adapter(task(1)))
    video.generator.fail = True
    with pytest.raises(RuntimeError, match="out of memory"):
        asyncio.run(video._use_adapter(task(2)))
    video.generator.fail = False
    asyncio.run(video._use_adapter(task(1)))
    asyncio.run(video._use_adapter(task(None)))
    assert video.generator.calls == ["1", "2", "1", None]
