from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file
from stitch.types import VersionRef
from tinker import LoraConfig

from spindle.backends.loom_publication import LoomSnapshots
from spindle.inference.bulletin import ImmutableSnapshotError, SnapshotBulletin
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX


class Adapter:
    """Small file-backed stand-in for the collective Loom trainer."""

    def __init__(self) -> None:
        self.weight = 1
        self.moment = 0
        self.saved: list[Path] = []

    def save_adapter(
        self, directory: Path, *, slot: int, optimizer_state: bool
    ) -> None:
        self.saved.append(directory)
        (directory / "adapter_config.json").write_text('{"r": 4}')
        save_file(
            {"weight": torch.tensor(self.weight)},
            directory / "adapter_model.safetensors",
        )
        if optimizer_state:
            (directory / "moment").write_text(str(self.moment))

    def load_adapter(self, uri: str, *, slot: int, optimizer_state: bool) -> None:
        self.weight = load_file(Path(uri) / "adapter_model.safetensors")[
            "weight"
        ].item()
        self.moment = int((Path(uri) / "moment").read_text()) if optimizer_state else 0


@pytest.fixture
def trainer() -> Adapter:
    return Adapter()


@pytest.fixture
def snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trainer: Adapter
) -> LoomSnapshots:
    monkeypatch.delenv("SPINDLE_CHECKPOINT_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(tmp_path / "bulletin"))
    monkeypatch.setenv("SPINDLE_DEFINITION_ID", "recipe")
    return LoomSnapshots(
        trainer,
        checkpoint_dir=tmp_path / "checkpoints",
        base_model="test/model",
        revision="abc",
    )


def capture(snapshots: LoomSnapshots, *, optimizer: bool = True) -> None:
    snapshots.capture_checkpoint(
        "model",
        "capture",
        destination="step",
        slot=0,
        lora_config=LoraConfig(rank=4, seed=42),
        optimizer_step=3,
        include_optimizer=optimizer,
    )


def test_capture_detaches_both_lanes_before_publication(
    trainer: Adapter, snapshots: LoomSnapshots, tmp_path: Path
) -> None:
    trainer.moment = 12
    capture(snapshots)
    receipt = snapshots.capture_sampler_snapshot(
        "model", "sampler", 7, slot=0, optimizer_step=3
    )
    trainer.weight, trainer.moment = 2, 9
    board = SnapshotBulletin(tmp_path / "bulletin")
    assert not snapshots.checkpoint_dir.exists()
    assert board.read_latest("model") is None

    uri = snapshots.persist_checkpoint("capture", "step")
    assert Path(uri) == snapshots.checkpoint_dir / "step/model"
    metadata = json.loads((Path(uri) / "metadata.json").read_text())
    assert metadata["engine_definition_id"] == "recipe"
    assert metadata["lora_config"]["seed"] == 42
    snapshots.publish_sampler_snapshot("sampler")
    assert not any(path.exists() for path in trainer.saved)
    assert (receipt.publish_version, receipt.optimizer_step) == (7, 3)
    ref = VersionRef("model", 7)
    assert board.read_latest("model") == ref
    assert load_file(board.resolve(ref) / "adapter_model.safetensors")["weight"] == 1
    config = LoraConfig(rank=4)
    assert (
        snapshots.load_checkpoint(
            uri, slot=1, lora_config=config, restore_optimizer=True
        )
        == 3
    )
    assert (trainer.weight, trainer.moment) == (1, 12)
    assert snapshots.load_checkpoint(uri, slot=1, lora_config=config) == 0
    assert (trainer.weight, trainer.moment) == (1, 0)


def test_failed_restore_keeps_live_adapter(
    trainer: Adapter, snapshots: LoomSnapshots
) -> None:
    capture(snapshots, optimizer=False)
    uri = snapshots.persist_checkpoint("capture", "step")
    trainer.weight = 99
    config = LoraConfig(rank=4)
    with pytest.raises(ValueError, match="optimizer"):
        snapshots.load_checkpoint(
            uri, slot=0, lora_config=config, restore_optimizer=True
        )
    with pytest.raises(ValueError, match="LoRA configuration"):
        snapshots.load_checkpoint(
            uri, slot=0, lora_config=LoraConfig(rank=4, train_mlp=False)
        )
    with pytest.raises(ValueError, match="outside"):
        snapshots.load_checkpoint(uri + "/../../..", slot=0, lora_config=config)
    snapshots.revision = "different"
    with pytest.raises(ValueError, match="revision"):
        snapshots.load_checkpoint(uri, slot=0, lora_config=config)
    assert trainer.weight == 99


def test_failed_publication_releases_capture_and_keeps_previous_weights(
    trainer: Adapter, snapshots: LoomSnapshots, tmp_path: Path
) -> None:
    snapshots.capture_sampler_snapshot("model", "first", 2, slot=0, optimizer_step=3)
    snapshots.publish_sampler_snapshot("first")
    trainer.weight = 2
    snapshots.capture_sampler_snapshot("model", "second", 2, slot=0, optimizer_step=4)
    with pytest.raises(ImmutableSnapshotError):
        snapshots.publish_sampler_snapshot("second")
    board = SnapshotBulletin(tmp_path / "bulletin")
    ref = VersionRef("model", 2)
    assert board.read_latest("model") == ref
    assert load_file(board.resolve(ref) / "adapter_model.safetensors")["weight"] == 1
    assert not any(path.exists() for path in trainer.saved)


def test_overwrite_rolls_back_and_recovers_interrupted_move(
    trainer: Adapter, snapshots: LoomSnapshots
) -> None:
    capture(snapshots)
    uri = snapshots.persist_checkpoint("capture", "step")
    trainer.weight = 2
    capture(snapshots)
    with pytest.raises(FileExistsError):
        snapshots.persist_checkpoint("capture", "step")
    volume = Mock()
    volume.commit.side_effect = RuntimeError("commit failed")
    snapshots.volume = volume
    capture(snapshots)
    with pytest.raises(RuntimeError, match="commit failed"):
        snapshots.persist_checkpoint("capture", "step", overwrite=True)
    assert load_file(Path(uri) / "adapter_model.safetensors")["weight"] == 1
    volume.commit.side_effect = None
    capture(snapshots)
    snapshots.persist_checkpoint("capture", "step", overwrite=True)
    Path(uri).rename(Path(uri).with_name(RETIRING_PREFIX + "model"))
    trainer.weight = 3
    snapshots.load_checkpoint(uri, slot=0, lora_config=LoraConfig(rank=4))
    assert trainer.weight == 2
    assert not any(path.exists() for path in trainer.saved)


@pytest.mark.parametrize("shared_expert", [False, True], ids=["gpt-oss", "qwen35-moe"])
def test_expert_publication_preserves_global_order_and_shared_factors(
    snapshots: LoomSnapshots, trainer: Adapter, tmp_path: Path, shared_expert: bool
) -> None:
    snapshots.capture_sampler_snapshot("model", "capture", 1, slot=0, optimizer_step=3)
    path = trainer.saved[-1]
    (path / "adapter_config.json").unlink()
    (path / "adapter_model.safetensors").unlink()
    axes = {
        "gate_proj": {"lora_A": None, "lora_B": 0},
        "up_proj": {"lora_A": None, "lora_B": 0},
        "down_proj": {"lora_A": 0, "lora_B": None},
    }
    config = {
        "expert_axis": axes,
        "format": "loom.gpt_oss_lora.v1",
        "r": 4,
        "lora_alpha": 8,
        "target_modules": [f"experts.{p}" for p in axes],
    }
    base = "model.language_model" if shared_expert else "model"
    mlp = f"{base}.layers.0.mlp"
    factors = {}
    for projection, axis in axes.items():
        for factor, dim in axis.items():
            shape = (4, 8) if factor == "lora_A" else (8, 4)
            if dim == 0:
                shape = (3, *shape)
            factors[f"{mlp}.experts.{projection}.{factor}.weight"] = torch.randn(shape)
    if shared_expert:
        factors[f"{mlp}.shared_expert.gate_proj.lora_A.weight"] = torch.randn(4, 8)
    (path / "loom_adapter_config.json").write_text(json.dumps(config))
    save_file(factors, path / "loom_adapter.safetensors")
    snapshots.publish_sampler_snapshot("capture")
    output = SnapshotBulletin(tmp_path / "bulletin").resolve(VersionRef("model", 1))
    actual = load_file(output / "adapter_model.safetensors")
    peft = json.loads((output / "adapter_config.json").read_text())
    assert peft["r"] == 4 and peft["lora_alpha"] == 8
    assert sorted(peft["target_modules"]) == sorted(axes)
    for key, value in factors.items():
        expected = (
            value.unsqueeze(0) if ".experts." in key and value.ndim == 2 else value
        )
        assert torch.equal(actual["base_model.model." + key], expected)
