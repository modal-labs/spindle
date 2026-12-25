from __future__ import annotations

import errno
import json
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import replace
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save, save_file
from tinker import LoraConfig

from spindle.backends import loom_sampler_publisher
from spindle.backends.loom_hf_checkpoint import peft_tensors, read_checkpoint
from spindle.backends.loom_publication import (
    LoomSnapshots,
    _install_checkpoint,
    _refresh_checkpoint,
    base_weights_digest,
    validate_checkpoint_metadata,
)
from spindle.backends.loom_sampler_publisher import (
    CapturedLoomSamplerSnapshot,
    CoalescedCommitter,
    SubprocessSamplerPublisher,
    _publish_shared,
    publish_sampler_snapshot,
)
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX
from spindle.weight_sync.types import VersionRef


def test_failed_overwrite_preserves_last_checkpoint(tmp_path: Path) -> None:
    target = tmp_path / "step/model"
    target.mkdir(parents=True)
    (target / "weights").write_text("original")

    def write(path: Path) -> None:
        path.mkdir()
        (path / "weights").write_text("updated")

    backup = target.with_name(RETIRING_PREFIX + target.name)
    volume = Mock()
    volume.commit.side_effect = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        _install_checkpoint(write, target, backup, overwrite=True, volume=volume)
    assert (target / "weights").read_text() == "original"

    target.rename(backup)
    _refresh_checkpoint(tmp_path, target, None)
    assert (target / "weights").read_text() == "original"


def test_base_weights_digest_hashes_manifest_files(tmp_path: Path) -> None:
    assert base_weights_digest(tmp_path) is None
    manifest = tmp_path / ".weights-manifest.json"
    manifest.write_text(
        json.dumps({"files": {"a.safetensors": "123", "b.json": "456"}})
    )
    first = base_weights_digest(tmp_path)
    assert first is not None
    manifest.write_text(
        json.dumps({"files": {"b.json": "456", "a.safetensors": "123"}})
    )
    assert base_weights_digest(tmp_path) == first


@pytest.mark.parametrize(
    ("overrides", "restore_optimizer", "match"),
    [
        ({"schema_version": 2}, False, "schema"),
        ({"backend": "megatron"}, False, "backend"),
        ({"checkpoint_format": "unknown_v9"}, False, "format"),
        ({"checkpoint_format": "hf_peft_lora_v1"}, True, "weights-only"),
        ({"base_model": "other/model"}, False, "base model"),
        ({"base_weights_digest": "aaa"}, False, "other base weights"),
        ({"lora_config": {"lora_type": "dora", "rank": 8}}, False, "LoRA layout"),
        ({"lora_config": {"rank": 16, "alpha": 16.0}}, False, "rank"),
        ({"lora_config": {"rank": 8, "alpha": 16.0}}, False, "configuration"),
        ({"lora_config": {"train_mlp": False}}, False, "train_mlp"),
        ({"has_optimizer": False}, True, "optimizer"),
    ],
)
def test_validate_checkpoint_metadata_rejects_incompatibilities(
    overrides: dict[str, object], restore_optimizer: bool, match: str
) -> None:
    base_meta: dict[str, object] = {
        "schema_version": 1,
        "checkpoint_format": "hf_peft_lora_v2",
        "backend": "loom",
        "base_model": "Qwen/Qwen3-8B",
        "weights_revision": "rev-1",
        "lora_config": {
            "lora_type": "canonical_lora",
            "rank": 8,
            "alpha": 8.0,
            "train_attn": True,
            "train_mlp": True,
            "train_unembed": True,
        },
        "optimizer_step": 3,
        "has_optimizer": True,
    }
    base_meta.update(overrides)
    with pytest.raises(ValueError, match=match):
        validate_checkpoint_metadata(
            base_meta,
            base_model="Qwen/Qwen3-8B",
            revision="rev-1",
            lora_config=LoraConfig(rank=8),
            restore_optimizer=restore_optimizer,
            deployment_weights_digest="bbb",
        )


def test_coalesced_committer_batches_and_propagates_errors() -> None:
    calls = 0
    started = threading.Event()
    release = threading.Event()

    def slow_commit() -> None:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=2.0)

    committer = CoalescedCommitter(slow_commit)
    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(committer.commit)
        assert started.wait(timeout=2.0)
        waiters = [pool.submit(committer.commit) for _ in range(3)]
        time.sleep(0.05)
        release.set()
        first.result()
        for waiter in waiters:
            waiter.result()
    assert calls == 2

    fail_started = threading.Event()
    fail_release = threading.Event()

    def failing_commit() -> None:
        fail_started.set()
        fail_release.wait(timeout=2.0)
        raise RuntimeError("volume commit failed")

    failing = CoalescedCommitter(failing_commit)
    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(failing.commit)
        assert fail_started.wait(timeout=2.0)
        f2 = pool.submit(failing.commit)
        time.sleep(0.05)
        fail_release.set()
        for fut in (f1, f2):
            with pytest.raises(RuntimeError, match="volume commit failed"):
                fut.result()


def test_subprocess_sampler_publisher_splits_gdn_and_unsqueezes_experts(
    tmp_path: Path,
) -> None:
    qkv_b = torch.randn(20, 4)
    expert = torch.randn(4, 16)
    snapshot = CapturedLoomSamplerSnapshot(
        model_id="run-1",
        base_model="Qwen/Qwen3.5-35B-A3B",
        rank=4,
        publish_version=3,
        bulletin_root=str(tmp_path),
        weights={
            "model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": torch.randn(4, 16),
            "model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": qkv_b,
            "model.layers.0.linear_attn.in_proj_z.lora_B.weight": torch.randn(8, 4),
            "model.layers.0.mlp.experts.gate_proj.lora_A.weight": expert,
        },
    )
    commits = 0

    def on_commit() -> None:
        nonlocal commits
        commits += 1
        if commits == 1:
            raise RuntimeError("volume commit failed")

    publisher = SubprocessSamplerPublisher(max_workers=1, commit_fn=on_commit)
    try:
        with pytest.raises(RuntimeError, match="volume commit failed"):
            publisher.publish(snapshot)
        assert publisher.publish(snapshot) is False
    finally:
        publisher.close()

    assert commits == 2
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("run-1", 3))
    weights = load_file(path / "adapter_model.safetensors")
    prefix = "base_model.model.model.layers.0"
    assert torch.equal(
        weights[f"{prefix}.mlp.experts.gate_proj.lora_A.weight"],
        expert.bfloat16().unsqueeze(0),
    )
    for proj, expected in zip("qkv", qkv_b.split((6, 6, 8)), strict=True):
        key = f"{prefix}.linear_attn.in_proj_{proj}.lora_B.weight"
        assert weights[key].dtype == torch.bfloat16
        assert torch.equal(weights[key], expected.bfloat16())


def adapter_snapshot(root: Path) -> CapturedLoomSamplerSnapshot:
    generator = torch.Generator().manual_seed(0)
    prefix = "base_model.model.model.layers"
    return CapturedLoomSamplerSnapshot(
        model_id="run-1",
        base_model="Qwen/Qwen3-8B",
        rank=4,
        publish_version=1,
        bulletin_root=str(root),
        weights={
            f"{prefix}.{layer}.self_attn.q_proj.lora_A.weight": torch.randn(
                4, 16, generator=generator
            ).bfloat16()
            for layer in range(2)
        },
    )


def test_single_file_export_matches_safetensors(tmp_path: Path) -> None:
    snapshot = adapter_snapshot(tmp_path)
    publish_sampler_snapshot(snapshot)
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("run-1", 1))
    assert (path / "adapter_model.safetensors").read_bytes() == save(
        snapshot.weights, metadata={"format": "pt"}
    )


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="Linux shared memory")
def test_full_shared_memory_leaves_publisher_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = adapter_snapshot(tmp_path)
    with closing(SubprocessSamplerPublisher(max_workers=1)) as publisher:
        with monkeypatch.context() as patch:
            full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            patch.setattr(os, "posix_fallocate", Mock(side_effect=full))
            with pytest.raises(OSError) as error:
                publisher.publish(snapshot)
            assert error.value.errno == errno.ENOSPC
        assert publisher.publish(snapshot)
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("run-1", 1))
    assert (
        load_file(path / "adapter_model.safetensors").keys() == snapshot.weights.keys()
    )


def _publish_or_die(
    snapshot: CapturedLoomSamplerSnapshot,
    shared: SharedMemory,
    shapes: dict[str, torch.Size],
) -> loom_sampler_publisher.Publication:
    """Kill the subprocess while syncing a payload or the latest pointer."""
    fsync = os.fsync
    root = Path(snapshot.bulletin_root)
    target = SnapshotBulletin(root).snapshot_dir(
        VersionRef(snapshot.model_id, snapshot.publish_version)
    )

    def die(fd: int) -> None:
        phase = "pointer" if target.exists() else "payload"
        for planned in root.parent.glob(f"death-{phase}-*"):
            planned.unlink()
            os.kill(os.getpid(), signal.SIGKILL)
        fsync(fd)

    os.fsync = die
    return _publish_shared(snapshot, shared, shapes)


@pytest.mark.parametrize(
    ("phase", "deaths"), [("payload", 1), ("payload", 2), ("pointer", 1)]
)
def test_killed_publisher_process_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, deaths: int
) -> None:
    monkeypatch.setattr(loom_sampler_publisher, "_publish_shared", _publish_or_die)
    blocks = []

    def shared_memory(*, create: bool, size: int) -> SharedMemory:
        blocks.append(SharedMemory(create=create, size=size))
        return blocks[-1]

    monkeypatch.setattr(loom_sampler_publisher, "SharedMemory", shared_memory)
    root = tmp_path / "bulletin"
    snapshot = adapter_snapshot(root)
    other = root / "run-1" / ".weight_v000002.other.tmp"
    other.mkdir(parents=True)
    with closing(SubprocessSamplerPublisher(max_workers=1)) as publisher:
        for death in range(deaths):
            (tmp_path / f"death-{phase}-{death}").touch()
        if deaths == 2:
            with pytest.raises(BrokenProcessPool):
                publisher.publish(snapshot)
            assert list(other.parent.iterdir()) == [other]
        assert publisher.publish(snapshot)

    assert not list(tmp_path.glob("death-*"))
    board = SnapshotBulletin(root)
    assert board.read_latest("run-1") == VersionRef("run-1", 1)
    path = board.resolve(VersionRef("run-1", 1))
    assert set(other.parent.iterdir()) == {other, path, other.parent / "latest"}
    torch.testing.assert_close(
        load_file(path / "adapter_model.safetensors"), snapshot.weights, rtol=0, atol=0
    )
    for block in blocks:
        with pytest.raises(FileNotFoundError):
            SharedMemory(block.name)


def test_concurrent_exports_survive_a_worker_death(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loom_sampler_publisher, "_publish_shared", _publish_or_die)
    first = adapter_snapshot(tmp_path / "first" / "bulletin")
    second = replace(
        adapter_snapshot(tmp_path / "second" / "bulletin"),
        model_id="run-2",
        weights={name: -value for name, value in first.weights.items()},
    )
    (tmp_path / "first").mkdir()
    (tmp_path / "first" / "death-payload-0").touch()
    with closing(SubprocessSamplerPublisher(max_workers=2)) as publisher:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(publisher.publish, (first, second)))
    for snapshot in (first, second):
        board = SnapshotBulletin(snapshot.bulletin_root)
        path = board.resolve(VersionRef(snapshot.model_id, 1))
        torch.testing.assert_close(
            load_file(path / "adapter_model.safetensors"),
            snapshot.weights,
            rtol=0,
            atol=0,
        )


def test_inkling_sampler_preserves_model_alias_and_rewrites_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(tmp_path))
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    prefix = "base_model.model.model.llm"
    weights = {
        f"{prefix}.layers.0.attn.gate_attn.lora_A.weight": torch.ones(1, 1),
        f"{prefix}.unembed.lora_A.weight": torch.ones(1, 1),
    }
    trainer = Mock()
    trainer.capture_adapter.return_value = Mock(config={"r": 1}, weights=weights)
    with closing(
        LoomSnapshots(
            trainer,
            base_model="my-inkling",
            preset="inkling-2-small",
            revision=None,
            checkpoint_dir=tmp_path,
        )
    ) as snapshots:
        snapshots.capture_sampler_snapshot("inkling", "id", 1, Mock(slot=0, step=0))
        with pytest.raises(ValueError, match="already exists"):
            snapshots.capture_sampler_snapshot("inkling", "id", 2, Mock(slot=0, step=0))
        snapshots.publish_sampler_snapshot("id")
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("inkling", 1))
    assert load_file(path / "adapter_model.safetensors").keys() == weights.keys()
    config = json.loads((path / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "my-inkling"
    assert config["target_modules"] == ["model.llm.layers.*.attn.gate_attn", "lm_head"]


def test_miles_dcp_restores_adam_and_resets_missing_linear_attention(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.lora_A"
    weights = torch.randn(4, 8)
    dcp.save(
        {
            "optimizer.step": torch.tensor(7),
            f"{name}.weight": weights,
            f"{name}.exp_avg": torch.full_like(weights, 0.1),
            f"{name}.exp_avg_sq": torch.full_like(weights, 0.2),
        },
        checkpoint_id=tmp_path / "miles" / "adapter_state",
        no_dist=True,
    )
    key = f"base_model.model.{name}.weight"
    gdn = "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight"
    gdn_a = gdn.replace(".lora_B.", ".lora_A.")
    shapes = {
        f"{proj}{field}": torch.Size([1]) if field == ".step" else weights.shape
        for proj in (key, gdn, gdn_a)
        for field in ("", ".step", ".exp_avg", ".exp_avg_sq", ".master")
    }
    restored, state, step = read_checkpoint(
        tmp_path, shapes, rank=4, restore_optimizer=True, miles=True
    )
    assert step == 7
    assert torch.equal(restored[key], weights)
    assert state is not None
    assert torch.equal(state[f"{key}.master"], weights)
    assert state[f"{key}.step"].item() == step
    assert (state[f"{key}.exp_avg"] == 0.1).all()
    assert (state[f"{key}.exp_avg_sq"] == 0.2).all()
    assert restored[gdn_a].any()
    assert not restored[gdn].any()
    assert not state[f"{gdn}.step"].any()


def test_peft_import_rejoins_gdn_and_rejects_independent_a_factors(
    tmp_path: Path,
) -> None:
    prefix = "base_model.model.model.layers.0.linear_attn"
    weights = {
        f"{prefix}.in_proj_qkv.lora_A.weight": torch.randn(4, 8),
        f"{prefix}.in_proj_qkv.lora_B.weight": torch.randn(20, 4),
        f"{prefix}.in_proj_z.lora_B.weight": torch.randn(8, 4),
    }
    shapes = {name: tensor.shape for name, tensor in weights.items()}
    hf = peft_tensors(weights)
    path = tmp_path / "adapter_model.safetensors"
    save_file(hf, path)
    restored, _, _ = read_checkpoint(
        tmp_path, shapes, rank=4, restore_optimizer=False, miles=False
    )
    torch.testing.assert_close(restored, weights)
    hf[f"{prefix}.in_proj_k.lora_A.weight"].add_(1)
    save_file(hf, path)
    with pytest.raises(ValueError, match="independent GDN"):
        read_checkpoint(tmp_path, shapes, rank=4, restore_optimizer=False, miles=False)
