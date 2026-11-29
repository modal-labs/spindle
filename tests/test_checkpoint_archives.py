import json
import os
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from spindle.checkpoint_archives import (
    ARCHIVE_DIRECTORY,
    ArchiveSource,
    _write_tar,
    materialize_archive,
)
from spindle.encoding import fingerprint


def training_source(directory: Path, generation: str) -> ArchiveSource:
    (directory / "miles").mkdir(parents=True)
    metadata = {"capture_id": generation}
    (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "miles" / "weights").write_text(generation)
    return ArchiveSource(str(directory), fingerprint("metadata", metadata))


def test_export_restarts_and_concurrent_readers_share_result(tmp_path: Path) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "first")
    conversions = 0

    def convert(capture: Path, destination: Path) -> None:
        nonlocal conversions
        conversions += 1
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        if conversions == 1:
            raise OSError("disk full")
        (destination / "adapter_model.safetensors").write_bytes(
            (capture / "miles" / "weights").read_bytes()
        )

    with pytest.raises(OSError, match="disk full"):
        materialize_archive(source, convert=convert)
    cache = directory / ARCHIVE_DIRECTORY
    assert not list(cache.iterdir())
    abandoned = cache / ".building-interrupted"
    abandoned.mkdir()
    (abandoned / "archive").write_bytes(b"partial")
    os.utime(abandoned, (0, 0))
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(materialize_archive, source, convert=convert) for _ in range(4)
        ]
        archives = {job.result() for job in jobs}
    assert not abandoned.exists()
    assert conversions == 2 and len(archives) == 1
    with tarfile.open(archives.pop()) as archive:
        member = archive.extractfile("adapter_model.safetensors")
        assert member is not None and member.read() == b"first"


def test_replacement_during_convert_cannot_publish_under_new_name(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "save"
    source = training_source(directory, "first")
    started = threading.Event()
    resume = threading.Event()

    def convert(capture: Path, destination: Path) -> None:
        started.set()
        assert resume.wait(5)
        assert (capture / "miles" / "weights").read_text() == "first"
        destination.mkdir()
        (destination / "adapter_config.json").write_text("{}")
        (destination / "adapter_model.safetensors").write_text("first")

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(materialize_archive, source, convert=convert)
        assert started.wait(5)
        directory.rename(tmp_path / "previous")
        training_source(directory, "second")
        resume.set()
        with pytest.raises(FileNotFoundError, match="replaced"):
            job.result()
    assert not (directory / ARCHIVE_DIRECTORY).exists()
    with pytest.raises(FileNotFoundError, match="replaced"):
        materialize_archive(source, convert=convert)


def test_pax_header_for_large_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = 2**33 + 1
    with (tmp_path / "adapter_model.safetensors").open("wb") as file:
        os.ftruncate(file.fileno(), size)
    (tmp_path / "adapter_config.json").write_text("{}")
    archive = tmp_path / "test.tar"

    def stop_before_payload(*args: object, **kwargs: object) -> None:
        raise InterruptedError

    monkeypatch.setattr(tarfile, "copyfileobj", stop_before_payload)
    with pytest.raises(InterruptedError):
        _write_tar(archive, tmp_path, {})
    with tarfile.open(archive) as tar:
        member = tar.next()
        assert member is not None and member.name == "adapter_model.safetensors"
        assert member.size == size and member.pax_headers["size"] == str(size)
