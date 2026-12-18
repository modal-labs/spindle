from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from stitch.types import VersionRef
from tinker import LoraConfig

from spindle.backends import loom_publication as publication
from spindle.backends.loom_publication import (
    _install_checkpoint,
    _refresh_checkpoint,
    base_weights_digest,
    validate_checkpoint_metadata,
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
        "checkpoint_format": "hf_peft_lora_v1",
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


def test_load_universal_checkpoint_reads_miles_dcp_and_cross_max_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp
    from torch import nn

    from spindle.backends.loom_hf_checkpoint import (
        load_universal_checkpoint,
        stage_hf_peft_snapshot,
    )

    # This plain torch module has no Loom adapter slots, even when Loom is installed.
    monkeypatch.setattr("spindle.backends.loom_hf_checkpoint._LoomAdapterSlot", None)

    class ToyModel(nn.Module):
        def __init__(self, max_rank: int) -> None:
            super().__init__()
            self.q_a = nn.Parameter(torch.zeros(max_rank, 8, dtype=torch.bfloat16))
            self.q_b = nn.Parameter(torch.zeros(8, max_rank, dtype=torch.bfloat16))
            self.gdn_a = nn.Parameter(torch.zeros(max_rank, 8, dtype=torch.bfloat16))
            self.gdn_b = nn.Parameter(torch.zeros(8, max_rank, dtype=torch.bfloat16))

    # 1. Universal HF PEFT save at max_rank=4 (active rank=4) -> restore at max_rank=8.
    src_model = ToyModel(max_rank=4)
    with torch.no_grad():
        src_model.q_a.copy_(torch.randn_like(src_model.q_a))
        src_model.q_b.copy_(torch.randn_like(src_model.q_b))
    src_opt = torch.optim.AdamW(src_model.parameters(), lr=1e-3)
    src_opt.state[src_model.q_a] = {
        "step": torch.tensor(5.0),
        "exp_avg": torch.ones_like(src_model.q_a, dtype=torch.float32) * 0.25,
        "exp_avg_sq": torch.ones_like(src_model.q_a, dtype=torch.float32) * 0.5,
    }
    src_opt.state[src_model.q_b] = {
        "step": torch.tensor(5.0),
        "exp_avg": torch.ones_like(src_model.q_b, dtype=torch.float32) * 0.75,
        "exp_avg_sq": torch.ones_like(src_model.q_b, dtype=torch.float32) * 1.25,
    }
    src_named = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": src_model.q_a,
        "model.layers.0.self_attn.q_proj.lora_B.weight": src_model.q_b,
    }
    peft_dir = tmp_path / "universal"
    writer = stage_hf_peft_snapshot(
        src_model,
        src_opt,
        named_params=src_named,
        base_model="Qwen/Qwen3-8B",
        rank=4,
        qk_dim=None,
        v_dim=None,
    )
    assert writer is not None
    writer(peft_dir)

    dst_model = ToyModel(max_rank=8)
    dst_opt = torch.optim.AdamW(dst_model.parameters(), lr=1e-3)
    dst_named = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": dst_model.q_a,
        "model.layers.0.self_attn.q_proj.lora_B.weight": dst_model.q_b,
    }
    step = load_universal_checkpoint(
        dst_model,
        dst_opt,
        named_params=dst_named,
        path=peft_dir,
        slot=0,
        rank=4,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
        restore_optimizer=True,
    )
    assert step == 5
    assert torch.equal(dst_model.q_a[:4], src_model.q_a)
    assert torch.equal(dst_model.q_a[4:], torch.zeros_like(dst_model.q_a[4:]))
    assert torch.equal(
        dst_opt.state[dst_model.q_a]["exp_avg"][:4],
        src_opt.state[src_model.q_a]["exp_avg"],
    )

    # 2. Miles v0.2.0 DCP checkpoint missing GDN linear_attn keys restores cleanly.
    miles_dir = tmp_path / "miles_ckpt" / "miles"
    state_dir = miles_dir / "adapter_state"
    state_dir.mkdir(parents=True)
    dcp_state = {
        "optimizer.step": torch.tensor(7, dtype=torch.int64),
        "model.layers.0.self_attn.q_proj.lora_A.weight": src_model.q_a.clone(),
        "model.layers.0.self_attn.q_proj.lora_A.exp_avg": torch.full((4, 8), 0.1),
        "model.layers.0.self_attn.q_proj.lora_A.exp_avg_sq": torch.full((4, 8), 0.2),
        "model.layers.0.self_attn.q_proj.lora_B.weight": src_model.q_b.clone(),
        "model.layers.0.self_attn.q_proj.lora_B.exp_avg": torch.full((8, 4), 0.3),
        "model.layers.0.self_attn.q_proj.lora_B.exp_avg_sq": torch.full((8, 4), 0.4),
    }
    dcp.save(
        dcp_state, storage_writer=dcp.FileSystemWriter(str(state_dir)), no_dist=True
    )

    gdn_model = ToyModel(max_rank=8)
    gdn_opt = torch.optim.AdamW(gdn_model.parameters(), lr=1e-3)
    gdn_named = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": gdn_model.q_a,
        "model.layers.0.self_attn.q_proj.lora_B.weight": gdn_model.q_b,
        "model.layers.0.linear_attn.in_proj_z.lora_A.weight": gdn_model.gdn_a,
        "model.layers.0.linear_attn.in_proj_z.lora_B.weight": gdn_model.gdn_b,
    }
    miles_step = load_universal_checkpoint(
        gdn_model,
        gdn_opt,
        named_params=gdn_named,
        path=tmp_path / "miles_ckpt",
        slot=0,
        rank=4,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
        restore_optimizer=True,
    )
    assert miles_step == 7
    assert torch.equal(gdn_model.q_a[:4], src_model.q_a)
    assert torch.equal(gdn_model.gdn_b, torch.zeros_like(gdn_model.gdn_b))


@pytest.mark.parametrize(
    "damage, message",
    [
        ("step", "missing optimizer step"),
        ("negative", "Invalid checkpoint optimizer step"),
        ("metadata", "does not match checkpoint metadata"),
        ("all", "Incomplete Adam optimizer state"),
        ("one", "Incomplete Adam optimizer state"),
        ("pair", "Incomplete Adam optimizer state"),
    ],
)
def test_invalid_optimizer_restore_preserves_live_state(
    tmp_path: Path, damage: str, message: str
) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    from spindle.backends.loom_hf_checkpoint import (
        load_universal_checkpoint,
        stage_hf_peft_snapshot,
    )

    model = torch.nn.Linear(2, 2, bias=False)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    named = {"q_proj.lora_A.weight": model.weight}
    writer = stage_hf_peft_snapshot(
        model,
        opt,
        named_params=named,
        base_model="tiny",
        rank=2,
        qk_dim=None,
        v_dim=None,
    )
    assert writer is not None
    writer(tmp_path)
    path = tmp_path / "optimizer.safetensors"
    state = load_file(path)
    if damage == "step":
        del state["step"]
    elif damage == "negative":
        state["step"] = torch.tensor(-1)
    elif damage == "metadata":
        state["step"] = torch.tensor(0)
    elif damage == "all":
        state = {"step": state["step"]}
    elif damage == "one":
        del state["base_model.model.q_proj.lora_A.weight.exp_avg"]
    elif damage == "pair":
        state = {
            "step": state["step"],
            "base_model.model.q_proj.lora_A.weight.master": model.weight.detach(),
        }
    save_file(state, path)
    with torch.no_grad():
        model.weight.fill_(123)
    before = opt.state[model.weight]
    with pytest.raises(ValueError, match=message):
        load_universal_checkpoint(
            model,
            opt,
            named_params=named,
            path=tmp_path,
            slot=0,
            rank=2,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
            restore_optimizer=True,
            expected_step=1,
        )
    assert torch.all(model.weight == 123)
    assert opt.state[model.weight] is before


def test_shared_checkpoint_mount_is_refreshed_before_readers_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "step" / "adapter"
    target.mkdir(parents=True)
    weights = target / "loom_adapter.safetensors"
    volume = Mock()
    events: list[str] = []

    def refresh() -> None:
        events.append("reload")
        weights.write_bytes(b"adapter")

    volume.reload.side_effect = refresh
    monkeypatch.setattr(publication, "_volume", lambda name: volume)
    decision: list[object] = []

    def broadcast(values: list[object], **kwargs: object) -> None:
        if decision:
            values[:] = decision
        else:
            decision[:] = values

    monkeypatch.setattr(publication.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(publication.dist, "get_rank", Mock(side_effect=[0, 1]))

    def read(uri: str, **kwargs: object) -> None:
        events.append((Path(uri) / weights.name).read_text())

    trainer = Mock()
    trainer.load_adapter.side_effect = read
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
    assert events == ["reload", "adapter", "adapter"]
