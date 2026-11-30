from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import modal

from spindle.checkpoint_archives import ARCHIVE_DIRECTORY
from spindle.errors import RecordNotFound

CHECKPOINT_VOLUME_NAME = "spindle-checkpoints"
CHECKPOINT_ROOT = "/checkpoints"
OWNERS_DIRECTORY = ".spindle-owners"

checkpoint_volume = modal.Volume.from_name(
    CHECKPOINT_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)


def _checkpoint_path(root: str, uri: str) -> Path:
    path = Path(uri).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("checkpoint path is outside configured storage")
    return path


def _owner_directory(root: str, model_id: str) -> Path:
    return Path(root) / OWNERS_DIRECTORY / hashlib.sha256(model_id.encode()).hexdigest()


def _owner_file(root: str, owner: str, model_id: str) -> Path:
    return _owner_directory(root, model_id) / (
        f"{hashlib.sha256(owner.encode()).hexdigest()}.json"
    )


def _write_owner_marker(root: str, owner: str, model_id: str) -> bool:
    path = _owner_file(root, owner, model_id)
    if path.is_file():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    partial.write_text(
        json.dumps({"owner": owner, "model_id": model_id}, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(partial, path)
    return True


def _has_owner_files(root: str, model_id: str) -> bool:
    directory = _owner_directory(root, model_id)
    return directory.is_dir() and any(directory.glob("*.json"))


def _checkpoint_entry(checkpoint: Path) -> dict[str, object]:
    size = 0
    for root, directories, names in checkpoint.walk():
        if ARCHIVE_DIRECTORY in directories:
            directories.remove(ARCHIVE_DIRECTORY)
        size += sum(
            (root / name).stat().st_size for name in names if (root / name).is_file()
        )
    metadata_file = checkpoint / "metadata.json"
    return {
        "model_id": checkpoint.name,
        "name": checkpoint.parent.name,
        "path": str(checkpoint),
        "time": metadata_file.stat().st_mtime,
        "size_bytes": size,
        "metadata": (
            json.loads(metadata_file.read_text(encoding="utf-8"))
            if metadata_file.is_file()
            else None
        ),
    }


def _scan_checkpoints(root: str, model_id: str | None) -> list[dict[str, object]]:
    root = Path(root)
    if not root.is_dir():
        return []
    entries = []
    for name_dir in root.iterdir():
        if not name_dir.is_dir() or name_dir.name.startswith("."):
            continue
        candidates = (
            [name_dir / model_id] if model_id is not None else name_dir.iterdir()
        )
        for checkpoint in candidates:
            if checkpoint.is_dir() and (checkpoint / "metadata.json").is_file():
                entries.append(_checkpoint_entry(checkpoint))
    return entries


class ModalCheckpointStorage:
    """Checkpoint callbacks for a mounted volume in either Modal deployment."""

    def __init__(self, volume, root: str = CHECKPOINT_ROOT, *, lock=None):
        self.volume = volume
        self.root = root
        self.lock = lock if lock is not None else asyncio.Lock()
        self._owned: set[tuple[str, str]] = set()

    async def record_owner(self, owner: str, model_id: str) -> None:
        key = (owner, model_id)
        if key in self._owned:
            return
        async with self.lock:
            path = _owner_file(self.root, owner, model_id)
            if not await asyncio.to_thread(path.is_file):
                await asyncio.to_thread(self.volume.reload)
                wrote = await asyncio.to_thread(
                    _write_owner_marker, self.root, owner, model_id
                )
                if wrote:
                    await asyncio.to_thread(self.volume.commit)
            self._owned.add(key)

    async def owns(self, owner: str, model_id: str) -> bool:
        key = (owner, model_id)
        if key in self._owned:
            return True
        path = _owner_file(self.root, owner, model_id)
        async with self.lock:
            if not await asyncio.to_thread(path.is_file):
                await asyncio.to_thread(self.volume.reload)
            if await asyncio.to_thread(path.is_file):
                self._owned.add(key)
                return True
            return False

    async def has_any_owner(self, model_id: str) -> bool:
        async with self.lock:
            if await asyncio.to_thread(_has_owner_files, self.root, model_id):
                return True
            await asyncio.to_thread(self.volume.reload)
            return await asyncio.to_thread(_has_owner_files, self.root, model_id)

    async def read_metadata(self, uri: str) -> dict[str, object]:
        path = _checkpoint_path(self.root, uri)
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            metadata = json.loads(
                await asyncio.to_thread(
                    (path / "metadata.json").read_text,
                    encoding="utf-8",
                )
            )
        if not isinstance(metadata, dict):
            raise ValueError("checkpoint metadata must be an object")
        return metadata

    async def list(self, model_id: str | None) -> list[dict[str, object]]:
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            return await asyncio.to_thread(_scan_checkpoints, self.root, model_id)

    async def delete(self, uri: str) -> None:
        path = _checkpoint_path(self.root, uri)
        async with self.lock:
            await asyncio.to_thread(self.volume.reload)
            try:
                await asyncio.to_thread(shutil.rmtree, path)
            except FileNotFoundError:
                raise RecordNotFound("checkpoint", uri) from None
            await asyncio.to_thread(self.volume.commit)
