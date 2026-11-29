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
from spindle.inference.bulletin import PEFT_FILES

ARCHIVE_DIRECTORY = ".spindle-archives"
FORMAT = "peft-pax-v1"
EXPORT_TIMEOUT_S = 3600


@dataclass(frozen=True)
class ArchiveSource:
    directory: str
    generation: str
    sampler: bool = False
    definition_id: str | None = None


def _digest(path: Path) -> str:
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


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

        direct = all((pinned / name).is_file() for name in PEFT_FILES)
        expected = {}
        if source.sampler:
            if not direct:
                raise FileNotFoundError("Incomplete sampler snapshot")
            try:
                expected = {
                    name: metadata["files"][name]["sha256"] for name in PEFT_FILES
                }
            except (KeyError, TypeError):
                raise ValueError("Invalid sampler snapshot manifest") from None
        elif direct:
            expected = {name: _digest(pinned / name) for name in PEFT_FILES}
        elif convert is None or not (pinned / "miles").is_dir():
            raise ValueError("This checkpoint has no portable LoRA weights")
        identity = expected or metadata.get("capture_id")
        if not identity:
            # Older DCP checkpoints predate capture IDs.
            identity = {
                str(file.relative_to(pinned)): _digest(file)
                for file in (pinned / "miles").rglob("*")
                if file.is_file()
            }
        key = fingerprint(FORMAT, [source.generation, identity])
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
                convert(pinned, peft)
            _write_tar(staging / "archive", peft, expected)
            os.replace(staging / "archive", archive)
            for previous in cache.glob(f"{FORMAT}-*.tar"):
                if previous != archive:
                    previous.unlink(missing_ok=True)
        if not os.path.samestat(os.fstat(fd), directory.stat()):
            raise FileNotFoundError("Checkpoint replaced")
        return directory / ARCHIVE_DIRECTORY / archive.name
