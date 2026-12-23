import asyncio
import json
import os
from pathlib import Path

import pytest
from stitch.types import PointerRewind, VersionRef

from spindle.inference import bulletin
from spindle.inference.bulletin import (
    ImmutableSnapshotError,
    SnapshotBulletin,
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
    assert len(commits) == 2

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


@pytest.mark.parametrize("batch_bytes", [4, 10, 16])
def test_publish_bytes_preserves_contents_and_enforces_immutability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_bytes: int
) -> None:
    monkeypatch.setattr(bulletin, "_WRITE_BATCH_BYTES", batch_bytes)
    commits = []
    board = SnapshotBulletin(tmp_path / "model", commit=lambda: commits.append(1))
    v1 = VersionRef("run-a", 1)
    files = {
        "adapter_model.safetensors": b"payload-v1",
        "adapter_config.json": b'{"r":8}',
    }

    assert board.publish_bytes(v1, files)
    assert not board.publish_bytes(v1, files)
    resolved = board.resolve(v1)
    assert (resolved / "adapter_model.safetensors").read_bytes() == b"payload-v1"
    assert (resolved / "adapter_config.json").read_bytes() == b'{"r":8}'
    assert len(commits) == 2

    with pytest.raises(ImmutableSnapshotError):
        board.publish_bytes(v1, {**files, "adapter_model.safetensors": b"tampered"})
    with pytest.raises(FileNotFoundError, match="missing PEFT payloads"):
        board.publish_bytes(VersionRef("run-a", 2), {"adapter_config.json": b"{}"})


def test_failed_writeback_leaves_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_writeback(fd: int) -> None:
        assert os.fstat(fd).st_size == 4
        raise OSError("writeback failed")

    monkeypatch.setattr(bulletin, "_WRITE_BATCH_BYTES", 4)
    monkeypatch.setattr(os, "fsync", fail_writeback)
    board = SnapshotBulletin(tmp_path)
    ref = VersionRef("run-a", 1)
    files = {"adapter_model.safetensors": b"multi-batch", "adapter_config.json": b"{}"}
    with pytest.raises(OSError, match="writeback failed"):
        board.publish_bytes(ref, files)
    assert board.read_latest("run-a") is None
    assert not list((tmp_path / "run-a").iterdir())
