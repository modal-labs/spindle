from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from stitch.types import VersionRef

from spindle.backends.loom_publication import (
    _install_checkpoint,
    _refresh_checkpoint,
)
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX


def test_failed_overwrite_preserves_last_checkpoint(tmp_path: Path) -> None:
    target = tmp_path / "step/model"
    target.mkdir(parents=True)
    (target / "weights").write_text("original")
    source = tmp_path / "capture"
    source.mkdir()
    (source / "weights").write_text("updated")
    backup = target.with_name(RETIRING_PREFIX + target.name)
    volume = Mock()
    volume.commit.side_effect = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        _install_checkpoint(source, target, backup, overwrite=True, volume=volume)
    assert (target / "weights").read_text() == "original"

    target.rename(backup)
    _refresh_checkpoint(tmp_path, target, None)
    assert (target / "weights").read_text() == "original"


def test_coalesced_committer_batches_and_propagates_errors() -> None:
    pytest.importorskip("torch")
    from spindle.backends.loom_sampler_publisher import CoalescedCommitter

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
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    from spindle.backends.loom_sampler_publisher import (
        CapturedLoomSamplerSnapshot,
        PackedSamplerBuffers,
        SubprocessSamplerPublisher,
    )

    qkv_a = torch.randn(4, 16, dtype=torch.bfloat16)
    qkv_b = torch.randn(20, 4, dtype=torch.bfloat16)
    exp_a = torch.randn(4, 16, dtype=torch.bfloat16)
    tensors = [
        ("model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", qkv_a),
        ("model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", qkv_b),
        ("model.layers.0.mlp.experts.gate_proj.lora_A.weight", exp_a),
    ]
    flats = []
    specs = []
    offset = 0
    for name, tensor in tensors:
        flat = tensor.reshape(-1)
        specs.append((name, offset, int(flat.numel()), tuple(tensor.shape)))
        flats.append(flat)
        offset += int(flat.numel())

    commits = 0

    def on_commit() -> None:
        nonlocal commits
        commits += 1
        if commits == 1:
            raise RuntimeError("volume commit failed")

    publisher = SubprocessSamplerPublisher(max_workers=1, commit_fn=on_commit)
    try:
        snapshot = CapturedLoomSamplerSnapshot(
            model_id="run-1",
            base_model="Qwen/Qwen3.5-4B",
            rank=4,
            publish_version=3,
            bulletin_root=str(tmp_path),
            bulletin_volume="",
            writer=True,
            packed=PackedSamplerBuffers(
                replicated_buf=torch.cat(flats),
                replicated_specs=tuple(specs),
                ep_buf=None,
                ep_specs=(),
                gdn_qk_dim=6,
                gdn_v_dim=8,
            ),
        )
        with pytest.raises(RuntimeError, match="volume commit failed"):
            publisher.publish(snapshot)
        assert publisher.publish(snapshot) is False
    finally:
        publisher.close()

    assert commits == 2
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("run-1", 3))
    weights = load_file(path / "adapter_model.safetensors")
    assert weights[
        "base_model.model.model.layers.0.mlp.experts.gate_proj.lora_A.weight"
    ].shape == (
        1,
        4,
        16,
    )
    assert torch.equal(
        weights["base_model.model.model.layers.0.linear_attn.in_proj_q.lora_B.weight"],
        qkv_b[:6],
    )
    assert torch.equal(
        weights["base_model.model.model.layers.0.linear_attn.in_proj_k.lora_B.weight"],
        qkv_b[6:12],
    )
    assert torch.equal(
        weights["base_model.model.model.layers.0.linear_attn.in_proj_v.lora_B.weight"],
        qkv_b[12:20],
    )


def test_inkling_sampler_rewrites_only_the_selected_targets(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from spindle.backends.loom_sampler_publisher import (
        CapturedLoomSamplerSnapshot,
        PackedSamplerBuffers,
        publish_sampler_snapshot,
    )

    snapshot = CapturedLoomSamplerSnapshot(
        model_id="inkling",
        base_model="thinkingmachines/Inkling-2-Small",
        rank=1,
        publish_version=1,
        bulletin_root=str(tmp_path),
        bulletin_volume="",
        writer=True,
        packed=PackedSamplerBuffers(
            replicated_buf=torch.ones(2),
            replicated_specs=(
                ("model.llm.layers.0.attn.gate_attn.lora_A.weight", 0, 1, (1, 1)),
                ("model.llm.unembed.lora_A.weight", 1, 1, (1, 1)),
            ),
            ep_buf=None,
            ep_specs=(),
            gdn_qk_dim=None,
            gdn_v_dim=None,
        ),
    )
    assert publish_sampler_snapshot(snapshot)
    path = SnapshotBulletin(tmp_path).resolve(VersionRef("inkling", 1))
    config = json.loads((path / "adapter_config.json").read_text())
    assert config["target_modules"] == ["model.llm.layers.*.attn.gate_attn", "lm_head"]
