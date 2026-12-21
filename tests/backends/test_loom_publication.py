from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from stitch.types import VersionRef
from tinker import LoraConfig

from spindle.backends import loom_publication as publication
from spindle.backends.loom_hf_checkpoint import peft_tensors, read_checkpoint
from spindle.backends.loom_publication import (
    _install_checkpoint,
    _refresh_checkpoint,
    base_weights_digest,
    validate_checkpoint_metadata,
)
from spindle.backends.loom_sampler_publisher import (
    CapturedLoomSamplerSnapshot,
    CoalescedCommitter,
    SubprocessSamplerPublisher,
    publish_sampler_snapshot,
)
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX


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
    ("overrides", "kwargs", "match"),
    [
        ({"schema_version": 2}, {}, "schema"),
        ({"backend": "megatron"}, {}, "backend"),
        ({"checkpoint_format": "unknown_v9"}, {}, "format"),
        (
            {"checkpoint_format": "hf_peft_lora_v1"},
            {"restore_optimizer": True},
            "weights-only",
        ),
        ({"base_model": "other/model"}, {}, "base model"),
        (
            {"base_weights_digest": "aaa"},
            {"deployment_weights_digest": "bbb"},
            "other base weights",
        ),
        (
            {"lora_config": {"lora_type": "dora", "rank": 8}},
            {},
            "LoRA layout",
        ),
        (
            {"lora_config": {"rank": 16, "alpha": 16.0}},
            {},
            "rank",
        ),
        (
            {"lora_config": {"rank": 8, "alpha": 16.0}},
            {},
            "configuration",
        ),
        (
            {"lora_config": {"rank": 8, "alpha": 8.0, "train_mlp": False}},
            {},
            "train_mlp",
        ),
        ({"has_optimizer": False}, {"restore_optimizer": True}, "optimizer"),
    ],
)
def test_validate_checkpoint_metadata_rejects_incompatibilities(
    overrides: dict[str, object],
    kwargs: dict[str, object],
    match: str,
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
    params = dict(kwargs)
    restore_optimizer = bool(params.pop("restore_optimizer", False))
    with pytest.raises(ValueError, match=match):
        validate_checkpoint_metadata(
            base_meta,
            base_model="Qwen/Qwen3-8B",
            revision="rev-1",
            lora_config=LoraConfig(rank=8),
            restore_optimizer=restore_optimizer,
            **params,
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


def test_inkling_sampler_rewrites_only_the_selected_targets(tmp_path: Path) -> None:
    prefix = "base_model.model.model.llm"
    snapshot = CapturedLoomSamplerSnapshot(
        model_id="inkling",
        base_model="thinkingmachines/Inkling-2-Small",
        rank=1,
        publish_version=1,
        bulletin_root=str(tmp_path),
        weights={
            f"{prefix}.layers.0.attn.gate_attn.lora_A.weight": torch.ones(1, 1),
            f"{prefix}.unembed.lora_A.weight": torch.ones(1, 1),
        },
    )
    assert publish_sampler_snapshot(snapshot)
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("inkling", 1))
    assert (
        load_file(path / "adapter_model.safetensors").keys() == snapshot.weights.keys()
    )
    config = json.loads((path / "adapter_config.json").read_text())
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


def test_shared_checkpoint_mount_is_refreshed_before_readers_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loom = pytest.importorskip("loom")
    target = tmp_path / "step" / "adapter"
    target.mkdir(parents=True)
    volume = Mock()
    events: list[str] = []

    def refresh() -> None:
        events.append("reload")
        save_file(
            {"layer.lora_A.weight": torch.ones(4, 2)},
            target / "adapter_model.safetensors",
        )

    volume.reload.side_effect = refresh
    monkeypatch.setattr(publication, "_volume", lambda name: volume)
    decisions: list[list[object]] = []

    def broadcast(values: list[object], **kwargs: object) -> None:
        if values[0] is None:
            values[:] = decisions.pop(0)
        else:
            decisions.append(values.copy())

    monkeypatch.setattr(publication.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(publication.dist, "get_rank", Mock(side_effect=[0, 1]))
    monkeypatch.setattr(publication.dist, "all_reduce", Mock())

    def restore(snapshot: loom.LoRASnapshot, *, slot: int) -> None:
        assert snapshot.weights["layer.lora_A.weight"].sum() == 8
        events.append("restore")

    trainer = Mock()
    trainer.capture_adapter.side_effect = [
        loom.LoRASnapshot({}, {"layer.lora_A.weight": torch.zeros(4, 2)}),
        None,
    ]
    trainer.restore_adapter.side_effect = restore
    for _ in range(2):
        snapshots = publication.LoomSnapshots(
            trainer,
            checkpoint_dir=tmp_path,
            base_model="tiny",
            revision=None,
            command_group=Mock(),
        )
        try:
            snapshots.load_checkpoint(
                str(target), slot=0, lora_config=LoraConfig(rank=4)
            )
        finally:
            snapshots.close()
    assert events == ["reload", "restore", "restore"]
