from __future__ import annotations

import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from stitch import MultiLoraSync
from tinker import LoraConfig

from spindle.backends.loom_hf_checkpoint import (
    peft_tensors,
    read_checkpoint,
    sglang_peft_config,
    sglang_peft_tensors,
)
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
    StitchLoomSamplerPublisher,
)
from spindle.backends.stitch_adapters import StitchControlTarget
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


def test_sglang_peft_tensors_and_config_handle_experts_gdn_and_gate_proj() -> None:
    qkv_a = torch.randn(4, 16, dtype=torch.bfloat16)
    qkv_b = torch.randn(20, 4, dtype=torch.bfloat16)
    z_b = torch.randn(8, 4, dtype=torch.bfloat16)
    shared_outer = torch.randn(4, 16, dtype=torch.bfloat16)
    per_expert_inner = torch.randn(32, 4, dtype=torch.bfloat16)

    mapped = sglang_peft_tensors(
        {
            "model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": qkv_a,
            "model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": qkv_b,
            "model.layers.0.linear_attn.in_proj_z.lora_B.weight": z_b,
            "model.layers.0.mlp.experts.gate_proj.lora_A.weight": shared_outer,
            "model.layers.0.mlp.experts.5.gate_proj.lora_B.weight": per_expert_inner,
        }
    )
    prefix = "base_model.model.model.layers.0"
    # GDN stays fused as in_proj_qkv + in_proj_z (no 3x lora_A clone).
    assert f"{prefix}.linear_attn.in_proj_qkv.lora_A.weight" in mapped
    assert f"{prefix}.linear_attn.in_proj_q.lora_A.weight" not in mapped
    # Shared outer 2D ExpertLoRA unsqueezed to [1, ...].
    assert mapped[f"{prefix}.mlp.experts.gate_proj.lora_A.weight"].shape == (1, 4, 16)
    # Per-expert 2D inner factor passed straight through without unsqueeze.
    assert mapped[f"{prefix}.mlp.experts.5.gate_proj.lora_B.weight"].shape == (32, 4)

    cfg = sglang_peft_config(
        {
            "rank": 4,
            "alpha": 4,
            "dense_paths": [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.gate_proj",
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.linear_attn.in_proj_qkv",
                "model.layers.0.linear_attn.in_proj_z",
            ],
            "expert_bank_paths": ["model.layers.0.mlp.experts"],
            "expert_gated": True,
        },
        base_model="Qwen/Qwen4-35B-A3B",
    )
    assert cfg["r"] == 4
    assert cfg["lora_alpha"] == 4
    assert "self_attn.gate_proj" in cfg["target_modules"]
    assert "mlp.gate_proj" in cfg["target_modules"]
    assert "in_proj_qkv" in cfg["target_modules"]
    assert "in_proj_z" in cfg["target_modules"]
    assert {"gate_proj", "up_proj", "down_proj"} <= set(cfg["target_modules"])


def test_stitch_loom_sampler_publisher_retries_commit_and_writes_adapter(
    tmp_path: Path,
) -> None:
    expert = torch.randn(4, 16, dtype=torch.bfloat16)
    weights = sglang_peft_tensors(
        {
            "model.layers.0.mlp.experts.gate_proj.lora_A.weight": expert,
        }
    )
    snapshot = CapturedLoomSamplerSnapshot(
        model_id="run-1",
        base_model="Qwen/Qwen3.5-35B-A3B",
        rank=4,
        publish_version=3,
        adapters_root=str(tmp_path),
        adapter_config={"r": 4, "target_modules": ["gate_proj"]},
        weights=weights,
    )
    commits = 0

    def on_commit() -> None:
        nonlocal commits
        commits += 1
        if commits == 1:
            raise RuntimeError("volume commit failed")

    publisher = StitchLoomSamplerPublisher(
        str(tmp_path),
        mode="in_place",
        commit_fn=on_commit,
        resolve_control=lambda: None,
    )
    with pytest.raises(RuntimeError, match="volume commit failed"):
        publisher.publish(snapshot)
    reply = publisher.publish(snapshot)
    assert commits == 2
    target_dir = tmp_path / reply["path"]
    loaded = load_file(target_dir / "adapter_model.safetensors")
    key = "base_model.model.model.layers.0.mlp.experts.gate_proj.lora_A.weight"
    assert torch.equal(loaded[key], expert.unsqueeze(0))
    assert json.loads((target_dir / "version.json").read_text()) == {
        "adapter": "run-1",
        "version": 3,
    }


def test_loom_rank_local_export_streams_into_multi_lora_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPINDLE_STITCH_ADAPTERS_ROOT", str(tmp_path))
    monkeypatch.delenv("SPINDLE_STITCH_ADAPTERS_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)

    fake_export = types.ModuleType("loom.export")

    def fake_meta(model: object, *, slot: int = 0) -> dict[str, Any]:
        assert slot == 0
        return {
            "slot": 0,
            "rank": 4,
            "alpha": 4,
            "dense_paths": [
                "model.layers.0.self_attn.gate_proj",
                "model.layers.0.linear_attn.in_proj_qkv",
            ],
            "expert_bank_paths": ["model.layers.0.mlp.experts"],
            "expert_gated": True,
        }

    def fake_iter(
        model: object, *, slot: int = 0, **_: object
    ) -> list[list[tuple[str, torch.Tensor]]]:
        assert slot == 0
        return [
            [
                (
                    "model.layers.0.self_attn.gate_proj.lora_A.weight",
                    torch.ones(4, 8, dtype=torch.bfloat16),
                ),
                (
                    "model.layers.0.mlp.experts.gate_proj.lora_A.weight",
                    torch.ones(4, 8, dtype=torch.bfloat16),
                ),
                (
                    "model.layers.0.mlp.experts.3.gate_proj.lora_B.weight",
                    torch.ones(16, 4, dtype=torch.bfloat16),
                ),
            ]
        ]

    fake_export.lora_slot_metadata = fake_meta  # type: ignore[attr-defined]
    fake_export.iter_local_lora_weights = fake_iter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "loom", types.ModuleType("loom"))
    monkeypatch.setitem(sys.modules, "loom.export", fake_export)

    published: list[dict[str, Any]] = []

    def make_sync(
        control_url: str, adapters_dir: Path, **kwargs: object
    ) -> MultiLoraSync:
        sync_kwargs: dict[str, Any] = {
            k: v for k, v in kwargs.items() if k in ("commit", "keep", "process_group")
        }
        sync = MultiLoraSync(
            control_url,
            adapters_dir,
            upload_mode="none",
            codec="auto",
            bpxz_min_bytes=0,
            **sync_kwargs,
        )
        sync.client.info = lambda: {  # type: ignore[method-assign]
            "inference_url": "https://engines",
            "capabilities": {"lora_codecs": ["safetensors", "bpxz0002"]},
        }
        sync.client.publish_adapter = lambda **kw: (  # type: ignore[method-assign]
            published.append(kw) or {"synced": 1}
        )
        return sync

    trainer = Mock(model=torch.nn.Linear(4, 4))
    with closing(
        LoomSnapshots(
            trainer,
            base_model="Qwen/Qwen4-35B-A3B",
            revision="rev-1",
            checkpoint_dir=tmp_path / "ckpt",
            resolve_control=lambda: StitchControlTarget(
                "https://control", "sid-1", "in_place"
            ),
            sync_factory=make_sync,
        )
    ) as snapshots:
        receipt = snapshots.capture_sampler_snapshot(
            "run-1", "cap-1", 1, Mock(slot=0, step=1)
        )
        assert receipt.publish_version == 1
        # Must NOT have fallen back to trainer.capture_adapter!
        trainer.capture_adapter.assert_not_called()
        snapshots.publish_sampler_snapshot("cap-1")

    assert len(published) == 1
    assert published[0]["lora_name"] == "run-1"
    assert published[0]["weight_version"] == "1"
    assert published[0]["start_id"] == "sid-1"
    out_dir = tmp_path / published[0]["path"]
    cfg = json.loads((out_dir / "adapter_config.json").read_text())
    assert "self_attn.gate_proj" in cfg["target_modules"]
    assert "in_proj_qkv" in cfg["target_modules"]
    assert json.loads((out_dir / "version.json").read_text()) == {
        "adapter": "run-1",
        "version": 1,
    }


def test_inkling_sampler_legacy_fallback_preserves_model_alias_and_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPINDLE_STITCH_ADAPTERS_ROOT", str(tmp_path))
    monkeypatch.delenv("SPINDLE_STITCH_ADAPTERS_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    monkeypatch.setattr(
        "spindle.backends.loom_publication.has_loom_local_lora_export",
        lambda: False,
    )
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
            resolve_control=lambda: None,
        )
    ) as snapshots:
        snapshots.capture_sampler_snapshot("inkling", "id", 1, Mock(slot=0, step=0))
        with pytest.raises(ValueError, match="already exists"):
            snapshots.capture_sampler_snapshot("inkling", "id", 2, Mock(slot=0, step=0))
        snapshots.publish_sampler_snapshot("id")
    sw_dir = tmp_path / "inkling" / "sampler_weights"
    (out_dir,) = [
        p for p in sw_dir.iterdir() if p.is_dir() and p.name.startswith(".v000001-")
    ]
    assert load_file(out_dir / "adapter_model.safetensors").keys() == weights.keys()
    config = json.loads((out_dir / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "my-inkling"
    assert config["target_modules"] == ["lm_head", "model.llm.layers.*.attn.gate_attn"]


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
