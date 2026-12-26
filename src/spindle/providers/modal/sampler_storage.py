"""Durable named sampler checkpoints on the configured bulletin volume.

``tinker://<run>/sampler_weights/<name>`` resolves to
``/bulletin/sampler_weights/<run>/<name>/metadata.json``, and
``external_weights`` paths likewise. The metadata pins the published adapter
version under Stitch's adapters volume; adapter tensors are not copied.
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import modal

from spindle.control_plane.records import SamplerArtifactRecord
from spindle.control_plane.service import path_component
from spindle.errors import RecordNotFound, SequenceConflict

BULLETIN_ROOT = "/bulletin"
PEFT_FILES = ("adapter_model.safetensors", "adapter_config.json")


def sampler_checkpoint_directory(root: str, model_path: str) -> Path:
    parts = model_path.removeprefix("tinker://").split("/")
    if (
        not model_path.startswith("tinker://")
        or len(parts) != 3
        or parts[1] not in {"sampler_weights", "external_weights"}
    ):
        raise FileNotFoundError(model_path)
    run = path_component(parts[0], "training_run_id")
    name = path_component(parts[2], "sampler checkpoint name")
    directory = Path(root) / parts[1] / run / name
    if not directory.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("sampler checkpoint is outside configured storage")
    return directory


def _read(directory: Path) -> SamplerArtifactRecord:
    return SamplerArtifactRecord.model_validate_json(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )


def _install(directory: Path, artifact: SamplerArtifactRecord) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=directory.parent))
    try:
        (temporary / "metadata.json").write_text(
            json.dumps(artifact.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        try:
            os.rename(temporary, directory)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            if _read(directory).model_dump(exclude={"telemetry_tags"}) != (
                artifact.model_dump(exclude={"telemetry_tags"})
            ):
                raise SequenceConflict(
                    artifact.model_id, artifact.export_seq_id
                ) from exc
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _find_adapter_dir(root: Path, model_id: str, version: int) -> Path | None:
    """Locate the published PEFT directory for `(model_id, version)` under `root`."""
    safe_model = path_component(model_id, "model_id")
    prefix = f".v{version:06d}-"
    candidates: list[Path] = []
    # 1. Stitch MultiLoraSync layout under `{root}/stitch_adapters/<pool>/<model>/sampler_weights/`
    stitch_root = root / "stitch_adapters"
    if stitch_root.is_dir():
        for pool_dir in sorted(stitch_root.iterdir()):
            sw_dir = pool_dir / safe_model / "sampler_weights"
            if sw_dir.is_dir():
                candidates.extend(
                    sorted(
                        p
                        for p in sw_dir.iterdir()
                        if p.is_dir() and p.name.startswith(prefix)
                    )
                )
                exact = sw_dir / str(version)
                if exact.is_dir():
                    candidates.append(exact)
    # 2. Direct `{root}/{model}/sampler_weights/` layout
    direct_sw = root / safe_model / "sampler_weights"
    if direct_sw.is_dir():
        candidates.extend(
            sorted(
                p
                for p in direct_sw.iterdir()
                if p.is_dir() and p.name.startswith(prefix)
            )
        )
        exact = direct_sw / str(version)
        if exact.is_dir():
            candidates.append(exact)
    for directory in reversed(candidates):
        if all((directory / name).is_file() for name in PEFT_FILES):
            return directory
    return None


class ModalSamplerStorage:
    def __init__(
        self,
        volume: modal.Volume,
        root: str = BULLETIN_ROOT,
        *,
        lock: asyncio.Lock | None = None,
    ) -> None:
        self.volume = volume
        self.root = root
        self.lock = lock if lock is not None else asyncio.Lock()

    async def read(self, model_path: str) -> SamplerArtifactRecord:
        directory = sampler_checkpoint_directory(self.root, model_path)
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            artifact = await asyncio.to_thread(_read, directory)
        if artifact.model_path != model_path:
            raise ValueError("sampler checkpoint metadata does not match its path")
        return artifact

    async def write(self, artifact: SamplerArtifactRecord) -> None:
        directory = sampler_checkpoint_directory(self.root, artifact.model_path)
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            await asyncio.to_thread(_install, directory, artifact)
            await asyncio.to_thread(self.volume.commit)

    async def external_weights_files(
        self, artifact: SamplerArtifactRecord
    ) -> dict[str, int]:
        identity = f"{artifact.model_id}-v{artifact.publish_version}"
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            directory = await asyncio.to_thread(
                _find_adapter_dir,
                Path(self.root),
                artifact.model_id,
                artifact.publish_version,
            )
            if directory is None:
                raise RecordNotFound("external weights snapshot", identity)
            return {name: (directory / name).stat().st_size for name in PEFT_FILES}

    async def read_external_weights(
        self, artifact: SamplerArtifactRecord, name: str
    ) -> AsyncIterator[bytes]:
        if name not in PEFT_FILES:
            raise FileNotFoundError(name)
        directory = _find_adapter_dir(
            Path(self.root), artifact.model_id, artifact.publish_version
        )
        if directory is None:
            raise FileNotFoundError(
                f"{artifact.model_id}-v{artifact.publish_version}/{name}"
            )
        # The Volume API keeps no file open on the mount; an open file would
        # fail every concurrent volume.reload() in this container.
        async for chunk in self.volume.read_file.aio(
            str(directory.relative_to(self.root) / name)
        ):
            yield chunk
