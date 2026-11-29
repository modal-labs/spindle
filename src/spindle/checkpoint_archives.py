"""Materialize a portable weights view beside its immutable checkpoint generation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tarfile
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from spindle.encoding import fingerprint
from spindle.inference.bulletin import PARAMETRIZATION_FILE, PEFT_FILES

ARCHIVE_DIRECTORY = ".spindle-archives"
FORMAT = "peft-pax-v2"
EXPORT_TIMEOUT_S = 3600


@dataclass(frozen=True)
class ArchiveSource:
    directory: str
    generation: str
    sampler: bool = False
    definition_id: str | None = None
    base_model: str | None = None


def _digest(path: Path) -> str:
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def adapter_shapes(directory: Path) -> dict[str, list[int]]:
    # Frontends that only issue URLs do not need safetensors.
    from safetensors import safe_open

    with safe_open(
        directory / "adapter_model.safetensors", framework="numpy"
    ) as weights:
        return {name: weights.get_slice(name).get_shape() for name in weights.keys()}


def _adapter_digests(directory: Path, manifest: dict | None) -> dict[str, str]:
    names = list(PEFT_FILES)
    if (directory / PARAMETRIZATION_FILE).exists() or (
        manifest and PARAMETRIZATION_FILE in manifest
    ):
        names.append(PARAMETRIZATION_FILE)
    expected = {}
    for name in names:
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or invalid adapter file: {name}")
        if manifest is None or (name == PARAMETRIZATION_FILE and name not in manifest):
            expected[name] = _digest(path)
        else:
            try:
                expected[name] = manifest[name]["sha256"]
            except (KeyError, TypeError):
                raise ValueError("Invalid sampler snapshot manifest") from None
    return expected


def _portable(directory: Path) -> bool:
    shapes = adapter_shapes(directory)
    return bool(shapes) and all(
        name.startswith("base_model.model.")
        and len(shape) == 2
        and (
            ".experts." not in name
            or name.split(".experts.", 1)[1].split(".", 1)[0].isdecimal()
        )
        for name, shape in shapes.items()
    )


class _VerifiedReader:
    def __init__(self, file: BinaryIO) -> None:
        self.file = file
        self.digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        chunk = self.file.read(size)
        self.digest.update(chunk)
        return chunk


def _write_tar(target: Path, peft: Path, expected: dict[str, str]) -> None:
    with tarfile.open(
        target, "w", format=tarfile.PAX_FORMAT, copybufsize=1024 * 1024
    ) as tar:
        for name in PEFT_FILES:
            path = peft / name
            with path.open("rb") as member:
                before = os.fstat(member.fileno())
                if path.is_symlink() or not stat.S_ISREG(before.st_mode):
                    raise ValueError("Invalid adapter file")
                info = tarfile.TarInfo(name)
                info.size = before.st_size
                if expected:
                    reader = _VerifiedReader(member)
                    tar.addfile(info, reader)
                    if reader.digest.hexdigest() != expected[name]:
                        raise ValueError(
                            "Checkpoint contents do not match their digest"
                        )
                else:
                    tar.addfile(info, member)
        tar.addfile(tarfile.TarInfo("checkpoint_complete"))


def materialize_archive(
    source: ArchiveSource,
    *,
    convert: Callable[[Path, Path], None] | None = None,
    serialized: bool = False,
) -> Path:
    directory = Path(source.directory)
    if directory.resolve() != directory:
        raise ValueError("Invalid checkpoint directory")
    with ExitStack() as stack:
        fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        # A replacement must never redirect an in-flight converter to a new generation.
        pinned = Path(f"/proc/self/fd/{fd}")
        if not serialized:
            # fcntl is unavailable on Windows hosts that submit Modal deployments.
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        marker = "snapshot.json" if source.sampler else "metadata.json"
        metadata = json.loads((pinned / marker).read_bytes())
        if source.sampler:
            if metadata.get("ref") != source.generation:
                raise ValueError("Snapshot version does not match the named checkpoint")
        elif fingerprint("metadata", metadata) != source.generation:
            raise FileNotFoundError("Checkpoint replaced")

        has_adapter = all((pinned / name).is_file() for name in PEFT_FILES)
        if source.sampler:
            if not has_adapter:
                raise FileNotFoundError("Incomplete sampler snapshot")
            if not isinstance(metadata.get("files"), dict):
                raise ValueError("Invalid sampler snapshot manifest")
        expected = (
            _adapter_digests(pinned, metadata.get("files") if source.sampler else None)
            if has_adapter
            else {}
        )
        direct = has_adapter and _portable(pinned)
        if not direct and (
            convert is None or not (has_adapter or (pinned / "miles").is_dir())
        ):
            raise ValueError("This checkpoint has no portable LoRA weights")
        identity = expected or metadata.get("capture_id")
        if not identity:
            # Older DCP checkpoints predate capture IDs.
            identity = {
                str(file.relative_to(pinned)): _digest(file)
                for file in (pinned / "miles").rglob("*")
                if file.is_file()
            }
        key = fingerprint(FORMAT, [source.generation, source.base_model, identity])
        cache = pinned / ARCHIVE_DIRECTORY
        cache.mkdir(exist_ok=True)
        archive = cache / f"{FORMAT}-{key}.tar"
        if cache.is_symlink() or archive.is_symlink():
            raise ValueError("Invalid archive cache")
        # A killed Volume worker can leave staging files past its execution timeout.
        for staging_dir in cache.glob(".building-*"):
            try:
                if (
                    not serialized
                    or staging_dir.stat().st_mtime < time.time() - EXPORT_TIMEOUT_S
                ):
                    shutil.rmtree(staging_dir)
            except FileNotFoundError:
                pass
        if not archive.is_file():
            staging = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(
                        dir=cache, prefix=".building-", ignore_cleanup_errors=True
                    )
                )
            )
            peft = pinned
            if not direct:
                assert convert is not None
                peft = staging / "peft"
                for name, digest in expected.items():
                    if (pinned / name).is_symlink() or _digest(pinned / name) != digest:
                        raise ValueError(
                            "Checkpoint contents do not match their digest"
                        )
                convert(pinned, peft)
            _write_tar(staging / "archive", peft, expected if direct else {})
            os.replace(staging / "archive", archive)
            for previous in cache.glob("peft-pax-*.tar"):
                if previous != archive:
                    previous.unlink(missing_ok=True)
        if not os.path.samestat(os.fstat(fd), directory.stat()):
            raise FileNotFoundError("Checkpoint replaced")
        return directory / ARCHIVE_DIRECTORY / archive.name
