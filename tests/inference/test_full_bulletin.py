import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from spindle.inference.fft_bulletin import (
    FFTSnapshotBulletin,
    FFTSnapshotNotFound,
    PointerRewind,
    VersionRef,
)


def exported(tmp_path, version: int):
    source = tmp_path / f"export-{version}"
    source.mkdir()
    shard = source / "model-00001-of-00001.safetensors"
    save_file(
        {"model.weight": np.array([version], dtype=np.float32)},
        shard,
    )
    (source / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": shard.stat().st_size},
                "weight_map": {"model.weight": shard.name},
            }
        ),
        encoding="utf-8",
    )
    return source


def test_full_snapshot_uses_payload_then_pointer_commit_and_publication_payload(
    tmp_path,
) -> None:
    commits = []
    board = FFTSnapshotBulletin(
        tmp_path / "bulletin",
        commit=lambda: commits.append(True),
    )
    ref = VersionRef("run-a", 1)

    assert board.publish(
        ref,
        exported(tmp_path, 1),
        metadata={"optimizer_step": 3, "base_version": 0},
    )

    assert commits == [True, True]
    assert board.read_latest("run-a") == ref
    assert board.resolve(ref) == board.snapshot_dir(ref)
    assert board.metadata(ref)["optimizer_step"] == 3
    assert board.publication_payload(ref) == {
        "manifest": "updates/run-a-v1/model.safetensors.index.json",
        "path": "updates/run-a-v1",
        "version": 1,
        "base_version": 0,
    }


def test_fft_snapshot_detects_corruption_and_rejects_rewind(tmp_path) -> None:
    board = FFTSnapshotBulletin(tmp_path / "bulletin")
    v1 = VersionRef("run-a", 1)
    v2 = VersionRef("run-a", 2)
    board.publish(v1, exported(tmp_path, 1), metadata={"optimizer_step": 1})
    board.publish(v2, exported(tmp_path, 2), metadata={"optimizer_step": 2})

    with pytest.raises(PointerRewind):
        board.advance(v1)

    (board.snapshot_dir(v1) / "config.json").write_text("corrupt", encoding="utf-8")
    with pytest.raises(FFTSnapshotNotFound):
        board.resolve(v1)


def test_full_snapshot_base_claim_is_idempotent(tmp_path) -> None:
    commits = []
    board = FFTSnapshotBulletin(
        tmp_path / "bulletin",
        commit=lambda: commits.append(True),
    )

    assert board.claim("run-a") == VersionRef("run-a", 0)
    assert board.claim("run-a") == VersionRef("run-a", 0)
    assert commits == [True]
