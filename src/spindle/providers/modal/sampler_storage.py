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
from typing import NamedTuple

import modal
from stitch.types import VersionRef

from spindle.control_plane.records import SamplerArtifactRecord
from spindle.control_plane.service import path_component
from spindle.errors import RecordNotFound, SequenceConflict
from spindle.inference.bulletin import (
    PEFT_FILES,
    PEFT_INDEX,
    SnapshotBulletin,
    weight_files,
)
from spindle.inference.safetensors_header import merge_headers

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


class _ExternalWeights(NamedTuple):
    sizes: dict[str, int]
    header: bytes
    # Weight files in order, with the offset of the first byte to send from each.
    parts: dict[str, int]


def _external_weights(directory: Path, ref: VersionRef) -> _ExternalWeights:
    """Describe a snapshot as the two files that PEFT and the Tinker CLI can read."""
    try:
        manifest = json.loads((directory / "snapshot.json").read_text())
        stored = {name: entry["size"] for name, entry in manifest["files"].items()}
        names = weight_files(directory, stored)
        if manifest["ref"] != ref.identity or any(
            (directory / name).stat().st_size != size for name, size in stored.items()
        ):
            raise ValueError(f"snapshot files do not match {ref.identity}")
    except (FileNotFoundError, ValueError) as exc:
        raise RecordNotFound("external weights snapshot", ref.identity) from exc
    weights, config = PEFT_FILES
    header, parts = b"", {weights: 0}
    if PEFT_INDEX in stored:
        header, starts = merge_headers(directory / name for name in names)
        parts = dict(zip(names, starts, strict=True))
    size = len(header) + sum(stored[name] - start for name, start in parts.items())
    return _ExternalWeights({weights: size, config: stored[config]}, header, parts)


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

    async def _describe_external_weights(
        self, artifact: SamplerArtifactRecord
    ) -> _ExternalWeights:
        ref = VersionRef(artifact.model_id, artifact.publish_version)
        directory = SnapshotBulletin(self.root).snapshot_dir(ref)
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            return await asyncio.to_thread(_external_weights, directory, ref)

    async def external_weights_files(
        self, artifact: SamplerArtifactRecord
    ) -> dict[str, int]:
        return (await self._describe_external_weights(artifact)).sizes

    async def read_external_weights(
        self, artifact: SamplerArtifactRecord, name: str
    ) -> AsyncIterator[bytes]:
        if name not in PEFT_FILES:
            raise FileNotFoundError(name)
        ref = VersionRef(artifact.model_id, artifact.publish_version)
        directory = SnapshotBulletin(self.root).snapshot_dir(ref)
        parts = {name: 0}
        if name == PEFT_FILES[0]:
            weights = await self._describe_external_weights(artifact)
            parts = weights.parts
            if weights.header:
                yield weights.header
        # The Volume API keeps no file open on the mount; an open file would
        # fail every concurrent volume.reload() in this container.
        for part, skip in parts.items():
            async for chunk in self.volume.read_file.aio(
                str(directory.relative_to(self.root) / part)
            ):
                if skip < len(chunk):
                    yield chunk[skip:]
                skip = max(0, skip - len(chunk))
