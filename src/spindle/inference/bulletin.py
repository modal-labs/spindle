import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import re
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
WRITEBACK_BYTES = 512 * 1024**2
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
        self._snapshot_files(ref, verify_hashes=True)
        return self.snapshot_dir(ref)

    def file_sizes(self, ref: VersionRef) -> dict[str, int]:
        """Check snapshot layout and sizes without rereading the weights."""
        files = self._snapshot_files(ref, verify_hashes=False)
        return {name: entry["size"] for name, entry in files.items()}

    def _snapshot_files(
        self, ref: VersionRef, *, verify_hashes: bool
    ) -> dict[str, Any]:
        target = self.snapshot_dir(ref)
        try:
            paths = {path.name: path for path in target.iterdir()}
            if paths.keys() != {*PEFT_FILES, _MANIFEST} or any(
                path.is_symlink() or not path.is_file() for path in paths.values()
            ):
                raise ValueError("unexpected snapshot files")
            manifest = json.loads(paths[_MANIFEST].read_text(encoding="utf-8"))
            files = manifest["files"]
            if manifest["ref"] != ref.identity or files.keys() != set(PEFT_FILES):
                raise ValueError("unexpected snapshot manifest")
            for name, entry in files.items():
                path = paths[name]
                if (
                    entry.keys() != {"sha256", "size"}
                    or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
                    or type(entry["size"]) is not int
                    or entry["size"] != path.stat().st_size
                    or (verify_hashes and entry != _file_manifest(path))
                ):
                    raise ValueError(f"invalid snapshot file: {name}")
        except (
            AttributeError,
            FileNotFoundError,
            KeyError,
            NotADirectoryError,
            TypeError,
            ValueError,
        ) as exc:
            raise SnapshotNotFound(ref.identity) from exc
        return files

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
        if files.keys() != set(PEFT_FILES):
            raise ValueError(f"expected exactly {PEFT_FILES}")

        def write(staging: Path | None) -> dict[str, Any]:
            return {
                name: _write_file(staging / name if staging else None, files[name])
                for name in PEFT_FILES
            }

        return self._publish(ref, write)

    def discard_staging(self, ref: VersionRef) -> None:
        """Remove temporary files left by a killed publisher of this version."""
        target = self.snapshot_dir(ref)
        for path in target.parent.glob(f".{target.name}.*.tmp"):
            shutil.rmtree(path)
        for path in target.parent.glob(f"{_POINTER_STAGING}{target.name}.*"):
            path.unlink()

    def _publish(
        self, ref: VersionRef, write: Callable[[Path | None], dict[str, Any]]
    ) -> bool:
        """Install the files that write puts in staging, using the manifest it returns.

        If the snapshot already exists, write gets None and only returns the manifest.
        """
        with self._lock:
            created = self._install(ref, write)
            superseded = False
            if not created:
                try:
                    installed = self._snapshot_files(ref, verify_hashes=True)
                except SnapshotNotFound as exc:
                    raise ImmutableSnapshotError(
                        f"{ref.identity} has missing or corrupted files"
                    ) from exc
                if installed != write(None):
                    raise ImmutableSnapshotError(ref.identity)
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


def _write_file(path: Path | None, parts: Iterable[Buffer]) -> dict[str, Any]:
    """Hash the same bytes we write. On retry, only compute the expected digest."""
    digest = hashlib.sha256()
    size = unsynced = 0
    with contextlib.nullcontext() if path is None else path.open("wb") as output:
        for part in parts:
            rest = memoryview(part).cast("B")
            while rest:
                chunk = rest[: WRITEBACK_BYTES - unsynced]
                rest = rest[len(chunk) :]
                digest.update(chunk)
                size += len(chunk)
                if output is None:
                    continue
                output.write(chunk)
                unsynced += len(chunk)
                if unsynced == WRITEBACK_BYTES:
                    _sync(output)
                    unsynced = 0
        if output is not None and (unsynced or not size):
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


def _atomic_write(path: Path, text: str) -> None:
    fd, temp = tempfile.mkstemp(
        dir=path.parent, prefix=f"{_POINTER_STAGING}{Path(text).name}."
    )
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
