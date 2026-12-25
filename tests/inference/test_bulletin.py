import asyncio
import hashlib
import json
import os
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import pytest
from stitch.types import PointerRewind, VersionRef

from spindle.inference import bulletin
from spindle.inference.bulletin import (
    ImmutableSnapshotError,
    PEFT_INDEX,
    SnapshotBulletin,
    SnapshotNotFound,
)


def export(tmp_path, name: str, payload: bytes):
    path = tmp_path / name
    path.mkdir()
    (path / "adapter_model.safetensors").write_bytes(payload)
    (path / "adapter_config.json").write_text(json.dumps({"r": 8}))
    return path


def test_publish_is_immutable_monotonic_and_historical(tmp_path):
    commits = []
    board = SnapshotBulletin(tmp_path / "model", commit=lambda: commits.append(1))
    v1 = VersionRef("run-a", 1)
    v2 = VersionRef("run-a", 2)
    source1 = export(tmp_path, "v1", b"one")
    source2 = export(tmp_path, "v2", b"two")

    assert board.publish(v1, source1)
    assert board.publish(v2, source2)
    assert not board.publish(v1, source1)
    assert board.read_latest("run-a") == v2
    assert (
        board.resolve(v1).joinpath("adapter_model.safetensors").read_bytes() == b"one"
    )
    assert (
        board.resolve(v2).joinpath("adapter_model.safetensors").read_bytes() == b"two"
    )
    assert len(commits) == 3

    different = export(tmp_path, "different", b"different")
    with pytest.raises(ImmutableSnapshotError):
        board.publish(v1, different)
    with pytest.raises(PointerRewind):
        board.advance(v1)


@pytest.mark.parametrize("failure", ["missing_file", "hash_error"])
def test_failed_publish_leaves_no_snapshot(tmp_path, monkeypatch, failure):
    board = SnapshotBulletin(tmp_path / "model")
    ref = VersionRef("run-a", 1)
    source = export(tmp_path, "v1", b"one")
    if failure == "missing_file":
        (source / "adapter_config.json").unlink()
    else:

        def fail(path):
            raise PermissionError(path)

        monkeypatch.setattr(bulletin, "_file_manifest", fail)

    with pytest.raises(OSError):
        board.publish(ref, source)

    run_dir = tmp_path / "model" / "run-a"
    assert not run_dir.exists() or list(run_dir.iterdir()) == []
    assert board.read_latest("run-a") is None


def test_runs_have_independent_pointers(tmp_path):
    board = SnapshotBulletin(tmp_path / "model")
    first = VersionRef("run-a", 9)
    second = VersionRef("run-b", 1)

    board.publish(first, export(tmp_path, "first", b"a"))
    board.publish(second, export(tmp_path, "second", b"b"))

    assert board.read_latest("run-a") == first
    assert board.read_latest("run-b") == second
    assert board.resolve(first).is_dir()


def test_publish_retries_commit(tmp_path):
    attempts = 0

    def commit():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("commit interrupted")

    board = SnapshotBulletin(tmp_path / "model", commit=commit)
    ref = VersionRef("run-a", 1)
    source = export(tmp_path, "source", b"one")

    with pytest.raises(RuntimeError, match="commit interrupted"):
        board.publish(ref, source)
    assert not board.publish(ref, source)
    assert attempts == 2


def test_superseded_retry_commits_before_reporting_success(tmp_path: Path) -> None:
    volume_is_down = True

    def commit() -> None:
        if volume_is_down:
            raise RuntimeError("commit failed")

    board = SnapshotBulletin(tmp_path / "model", commit=commit)
    first, second = (export(tmp_path, name, name.encode()) for name in ("v1", "v2"))
    for version, source in ((1, first), (2, second), (1, first)):
        with pytest.raises(RuntimeError, match="commit failed"):
            board.publish(VersionRef("run-a", version), source)
    volume_is_down = False
    assert board.publish(VersionRef("run-a", 1), first) is False
    assert board.read_latest("run-a") == VersionRef("run-a", 2)


@pytest.mark.parametrize("payload", [None, b"corrupted"], ids=["missing", "corrupted"])
def test_superseded_retry_checks_installed_files(
    tmp_path: Path, payload: bytes | None
) -> None:
    commits = []
    board = SnapshotBulletin(tmp_path / "model", commit=lambda: commits.append(1))
    first, second = (export(tmp_path, name, name.encode()) for name in ("v1", "v2"))
    board.publish(VersionRef("run-a", 1), first)
    board.publish(VersionRef("run-a", 2), second)
    weights = board.snapshot_dir(VersionRef("run-a", 1)) / "adapter_model.safetensors"
    if payload is None:
        weights.unlink()
    else:
        weights.write_bytes(payload)

    with pytest.raises(ImmutableSnapshotError, match="missing or corrupted"):
        board.publish(VersionRef("run-a", 1), first)
    assert len(commits) == 2


SHARDS = (
    "adapter_model-00001-of-00002.safetensors",
    "adapter_model-00002-of-00002.safetensors",
)


def sharded_snapshot(
    root: Path, shards: tuple[str, ...], indexed: tuple[str, ...]
) -> Path:
    """Write a snapshot whose manifest matches its files, whatever the layout."""
    path = SnapshotBulletin(root).snapshot_dir(VersionRef("run-a", 1))
    path.mkdir(parents=True)
    index = {"weight_map": {str(n): name for n, name in enumerate(indexed)}}
    files = {name: name.encode() for name in shards} | {
        "adapter_config.json": b"{}",
        PEFT_INDEX: json.dumps(index).encode(),
    }
    for name, data in files.items():
        (path / name).write_bytes(data)
    entries = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        for name, data in files.items()
    }
    manifest = {"ref": VersionRef("run-a", 1).identity, "files": entries}
    (path / "snapshot.json").write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize(
    ("shards", "indexed"),
    [
        (SHARDS[:1], SHARDS),
        (SHARDS[:1], SHARDS[:1]),
        (SHARDS, SHARDS[:1]),
        ((*SHARDS, "adapter_model.safetensors"), SHARDS),
        (("adapter_model.safetensors",), ("adapter_model.safetensors",)),
        (("../escaped.safetensors",), ("../escaped.safetensors",)),
        ((), ()),
    ],
    ids=["unlisted", "missing", "unindexed", "mixed", "single", "unsafe", "empty"],
)
def test_resolve_rejects_incomplete_or_mixed_shards(
    tmp_path: Path, shards: tuple[str, ...], indexed: tuple[str, ...]
) -> None:
    sharded_snapshot(tmp_path, shards, indexed)
    with pytest.raises(SnapshotNotFound):
        SnapshotBulletin(tmp_path).resolve(VersionRef("run-a", 1))


def test_resolve_requires_shards_on_disk_to_match_the_manifest(tmp_path: Path) -> None:
    path = sharded_snapshot(tmp_path, SHARDS, SHARDS)
    board, ref = SnapshotBulletin(tmp_path), VersionRef("run-a", 1)
    assert board.resolve(ref) == path

    stray = path / "adapter_model.safetensors"
    stray.write_bytes(b"stray")
    with pytest.raises(SnapshotNotFound):
        board.resolve(ref)
    stray.unlink()
    (path / SHARDS[1]).unlink()
    with pytest.raises(SnapshotNotFound):
        board.resolve(ref)


@pytest.mark.parametrize("sync_bytes", [4, 10, 16])
def test_publish_files_bounds_unsynced_bytes_across_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sync_bytes: int
) -> None:
    synced = defaultdict[int, list[int]](lambda: [0])

    def fsync(fd: int) -> None:
        status = os.fstat(fd)
        synced[status.st_ino].append(status.st_size)

    monkeypatch.setattr(bulletin, "WRITEBACK_BYTES", 2 * sync_bytes)
    monkeypatch.setattr(os, "fsync", fsync)
    board = SnapshotBulletin(tmp_path)
    ref = VersionRef("run-a", 1)
    files = {
        "adapter_model.safetensors": [b"pay", b"", b"load-v1"],
        "adapter_config.json": [b"{}"],
    }
    assert board.publish_files(ref, files)
    assert not board.publish_files(ref, files)
    path = board.resolve(ref)
    for name, parts in files.items():
        data = b"".join(parts)
        assert (path / name).read_bytes() == data
        sizes = synced[(path / name).stat().st_ino]
        assert sizes[-1] == len(data)
        assert all(after - before <= sync_bytes for before, after in pairwise(sizes))
    with pytest.raises(ImmutableSnapshotError):
        board.publish_files(ref, {**files, "adapter_model.safetensors": [b"tampered"]})


def test_failed_writeback_leaves_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_writeback(fd: int) -> None:
        if os.fstat(fd).st_size == 4:
            raise OSError("writeback failed")

    monkeypatch.setattr(bulletin, "WRITEBACK_BYTES", 8)
    monkeypatch.setattr(os, "fsync", fail_writeback)
    board = SnapshotBulletin(tmp_path)
    files = {"adapter_model.safetensors": [b"payload"], "adapter_config.json": [b"{}"]}
    with pytest.raises(OSError, match="writeback failed"):
        board.publish_files(VersionRef("run-a", 1), files)
    assert board.read_latest("run-a") is None
    assert not list((tmp_path / "run-a").iterdir())


def test_resolve_rejects_corrupted_snapshot(tmp_path):
    board = SnapshotBulletin(tmp_path / "model")
    ref = VersionRef("run-a", 1)
    board.publish(ref, export(tmp_path, "source", b"one"))
    board.snapshot_dir(ref).joinpath("adapter_model.safetensors").write_bytes(
        b"corrupted"
    )

    with pytest.raises(FileNotFoundError):
        board.resolve(ref)


def test_refresh_retries_transient_open_files(tmp_path):
    attempts = 0

    def refresh():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("there are open files preventing the operation")

    asyncio.run(SnapshotBulletin(tmp_path, refresh=refresh).refresh())
    assert attempts == 3
