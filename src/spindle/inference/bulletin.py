import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Buffer, Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO, Any

from stitch.types import VersionRef, decide_pointer_move

PEFT_FILES = ("adapter_model.safetensors", "adapter_config.json")
PEFT_INDEX = "adapter_model.safetensors.index.json"
WRITEBACK_BYTES = 512 * 1024**2
MAX_WRITERS = 8
_MANIFEST = "snapshot.json"
_POINTER = "latest"
_POINTER_STAGING = ".latest."


class SnapshotNotFound(FileNotFoundError):
    pass


class ImmutableSnapshotError(RuntimeError):
    pass


class SnapshotBulletin:
    def __init__(
        self,
        root: str | Path,
        *,
        refresh: Callable[[], Any] | None = None,
        commit: Callable[[], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self._refresh = refresh
        self._commit = commit
        self._lock = threading.RLock()

    async def refresh(self) -> None:
        if self._refresh is None:
            return
        for attempt in range(20):
            try:
                result = await asyncio.to_thread(self._refresh)
                if inspect.isawaitable(result):
                    await result
                return
            except RuntimeError as exc:
                if "open files" not in str(exc) or attempt == 19:
                    raise
                await asyncio.sleep(0.25)

    def read_latest(self, run_id: str) -> VersionRef | None:
        path = self._run_dir(run_id) / _POINTER
        if not path.exists():
            return None
        text = path.read_text(encoding="utf-8").strip()
        return VersionRef.parse(text) if text else None

    def snapshot_dir(self, ref: VersionRef) -> Path:
        self._validate_ref(ref)
        return self._run_dir(ref.run_id) / Path(ref.identity).name

    def resolve(self, ref: VersionRef) -> Path:
        target = self.snapshot_dir(ref)
        try:
            manifest = json.loads((target / _MANIFEST).read_text(encoding="utf-8"))
            weight_files(target, manifest["files"])
            valid = manifest["ref"] == ref.identity and all(
                _file_manifest(target / name) == entry
                for name, entry in manifest["files"].items()
            )
        except (
            AttributeError,
            FileNotFoundError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            raise SnapshotNotFound(ref.identity) from exc
        if not valid:
            raise SnapshotNotFound(ref.identity)
        return target

    def advance(self, ref: VersionRef) -> bool:
        self._validate_ref(ref)
        with self._lock:
            current = self.read_latest(ref.run_id)  # ty: ignore[invalid-argument-type]
            if current == ref:
                return False
            decide_pointer_move(current, ref)
            run_dir = self._run_dir(ref.run_id)
            run_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(run_dir / _POINTER, ref.identity)
            return True

    def publish(self, ref: VersionRef, source_dir: str | Path) -> bool:
        source = Path(source_dir)
        with ThreadPoolExecutor(max_workers=1) as hasher:
            files = hasher.submit(
                lambda: {name: _file_manifest(source / name) for name in PEFT_FILES}
            )

            def write(staging: Path | None) -> dict[str, Any]:
                if staging is not None:
                    for name in PEFT_FILES:
                        shutil.copy2(source / name, staging / name)
                return files.result()

            return self._publish(ref, write)

    def publish_files(
        self, ref: VersionRef, files: Mapping[str, Sequence[Buffer]]
    ) -> bool:
        """Write and hash files directly in the bulletin, each from its parts in order."""
        writers = min(MAX_WRITERS, len(files))
        # Every writer can have one batch waiting to sync, so they split the limit.
        sync_bytes = WRITEBACK_BYTES // writers

        def write(staging: Path | None) -> dict[str, Any]:
            def write_one(name: str) -> dict[str, Any]:
                return _write_file(staging and staging / name, files[name], sync_bytes)

            with ThreadPoolExecutor(writers) as pool:
                return dict(zip(files, pool.map(write_one, files), strict=True))

        return self._publish(ref, write)

    def discard_staging(self, run_id: str) -> None:
        """Remove what a killed publisher left. Nothing may be publishing this run."""
        run_dir = self._run_dir(run_id)
        for path in run_dir.glob(".*.tmp"):
            shutil.rmtree(path)
        for path in run_dir.glob(f"{_POINTER_STAGING}*"):
            path.unlink()

    def _publish(
        self, ref: VersionRef, write: Callable[[Path | None], dict[str, Any]]
    ) -> bool:
        """Install the files that write puts in staging, using the manifest it returns.

        If the snapshot already exists, write gets None and only returns the manifest.
        """
        target = self.snapshot_dir(ref)
        with self._lock:
            created = self._install(ref, write)
            superseded = False
            if not created:
                if _read_manifest(target) != {
                    "ref": ref.identity,
                    "files": write(None),
                }:
                    raise ImmutableSnapshotError(ref.identity)
                try:
                    self.resolve(ref)
                except SnapshotNotFound as exc:
                    raise ImmutableSnapshotError(
                        f"{ref.identity} has missing or corrupted files"
                    ) from exc
                current = self.read_latest(ref.run_id)  # ty: ignore[invalid-argument-type]
                superseded = current is not None and current.version > ref.version
            moved = not superseded and self.advance(ref)
            # Local files do not prove that an earlier attempt's commit succeeded.
            if self._commit is not None:
                self._commit()
            return created or moved

    def _install(
        self, ref: VersionRef, write: Callable[[Path | None], dict[str, Any]]
    ) -> bool:
        target = self.snapshot_dir(ref)
        if target.exists():
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            temp.mkdir()
            files = write(temp)
            weight_files(temp, files)
            (temp / _MANIFEST).write_text(
                json.dumps(
                    {"ref": ref.identity, "files": files},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            try:
                os.rename(temp, target)
            except OSError:
                if not target.exists():
                    raise
                return False
            return True
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    @staticmethod
    def _validate_ref(ref: VersionRef) -> None:
        run_id = ref.run_id
        if (
            not run_id
            or ref.version <= 0
            or Path(run_id).name != run_id
            or run_id in {".", ".."}
        ):
            raise ValueError(f"invalid LoRA snapshot ref: {ref.identity}")

    def _run_dir(self, run_id: str | None) -> Path:
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError(f"invalid LoRA run: {run_id!r}")
        return self.root / run_id


def weight_files(directory: Path, files: Mapping[str, Any]) -> list[str]:
    """Return the weight files a manifest lists, or raise ValueError if any are wrong.

    A snapshot holds either one weight file, or shards 1 to N and their index.
    """
    weights, config = PEFT_FILES
    listed = files.keys() - {config, PEFT_INDEX}
    expected = {weights}
    if PEFT_INDEX in files:
        count = len(listed)
        expected = {
            f"adapter_model-{shard:05}-of-{count:05}.safetensors"
            for shard in range(1, count + 1)
        }
    stored = {path.name for path in directory.glob("*.safetensors*")}
    if (
        not listed
        or listed != expected
        or config not in files
        or stored != files.keys() - {config}
        or (PEFT_INDEX in files and _indexed_files(directory / PEFT_INDEX) != expected)
    ):
        raise ValueError(f"incomplete or mixed LoRA weight files in {directory}")
    return sorted(listed)


def _indexed_files(path: Path) -> set[str]:
    try:
        return set(json.loads(path.read_text(encoding="utf-8"))["weight_map"].values())
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid safetensors index: {path}") from exc


def _write_file(
    path: Path | None, parts: Iterable[Buffer], sync_bytes: int
) -> dict[str, Any]:
    """Write and hash parts, syncing every sync_bytes; without a path, only hash them."""
    digest = hashlib.sha256()
    size = unsynced = 0
    with contextlib.nullcontext() if path is None else path.open("wb") as output:
        for part in parts:
            rest = memoryview(part)
            while rest:
                chunk = rest[: sync_bytes - unsynced]
                rest = rest[len(chunk) :]
                digest.update(chunk)
                size += len(chunk)
                if output is None:
                    continue
                output.write(chunk)
                unsynced += len(chunk)
                if unsynced == sync_bytes:
                    _sync(output)
                    unsynced = 0
        if output is not None:
            _sync(output)
    return {"sha256": digest.hexdigest(), "size": size}


def _sync(output: IO[bytes]) -> None:
    output.flush()
    os.fsync(output.fileno())


def _file_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "size": path.stat().st_size}


def _read_manifest(target: Path) -> dict[str, Any]:
    try:
        return json.loads((target / _MANIFEST).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ImmutableSnapshotError(str(target)) from exc


def _atomic_write(path: Path, text: str) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=_POINTER_STAGING)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
        raise
