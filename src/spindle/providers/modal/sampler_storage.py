"""Durable named sampler checkpoints on the configured bulletin volume.

``tinker://<run>/sampler_weights/<name>`` resolves to
``/bulletin/sampler_weights/<run>/<name>/metadata.json``, and
``external_weights`` paths likewise. The metadata pins the existing bulletin
snapshot; adapter tensors are not copied.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile

import modal

from spindle.control_plane.records import SamplerArtifactRecord
from spindle.control_plane.service import path_component
from spindle.errors import RecordNotFound, SequenceConflict
from spindle.inference.bulletin import (
    PEFT_FILES,
    POINTER,
    SnapshotBulletin,
    SnapshotNotFound,
)
from spindle.weight_sync.types import VersionRef

from .kv import retry_rate_limited

BULLETIN_ROOT = "/bulletin"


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

    async def published_version(self, model_id: str) -> int | None:
        """The newest version the model's trainer committed, or None before the first."""

        async def read() -> bytes:
            chunks = self.volume.read_file.aio(f"{model_id}/{POINTER}")
            return b"".join([chunk async for chunk in chunks])

        try:
            pointer = await retry_rate_limited(read)
        except FileNotFoundError:
            return None
        ref = VersionRef.parse(pointer.decode().strip())
        if ref.run_id != model_id:
            raise ValueError(f"unexpected snapshot for {model_id}: {ref.identity}")
        return ref.version

    async def external_weights_files(
        self, artifact: SamplerArtifactRecord
    ) -> dict[str, int]:
        ref = VersionRef(artifact.model_id, artifact.publish_version)
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            try:
                return await asyncio.to_thread(
                    SnapshotBulletin(self.root).file_sizes, ref
                )
            except SnapshotNotFound as exc:
                raise RecordNotFound("external weights snapshot", ref.identity) from exc

    async def read_external_weights(
        self, artifact: SamplerArtifactRecord, name: str
    ) -> AsyncIterator[bytes]:
        if name not in PEFT_FILES:
            raise FileNotFoundError(name)
        ref = VersionRef(artifact.model_id, artifact.publish_version)
        directory = SnapshotBulletin(self.root).snapshot_dir(ref)
        # The Volume API keeps no file open on the mount; an open file would
        # fail every concurrent volume.reload() in this container.
        async for chunk in self.volume.read_file.aio(
            str(directory.relative_to(self.root) / name)
        ):
            yield chunk
