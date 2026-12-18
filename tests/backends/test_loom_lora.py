"""The tiny GPT-OSS fixture requires a Loom source checkout."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from stitch.types import VersionRef
from tinker import AdamParams, Datum, LoraConfig, ModelInput

from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
from spindle.errors import BackendFailed, EngineSaturated
from spindle.inference.bulletin import SnapshotBulletin

loom = pytest.importorskip("loom")

from spindle.backends.loom_batch import _columns  # noqa: E402
from spindle.backends.loom_lora import LoomBackend  # noqa: E402

SPEC = ModelSpec("tiny", "lora", LoraConfig(rank=4, seed=4))
ADAM = AdamParams(learning_rate=1e-3)


def test_context_parallel_targets_follow_each_document() -> None:
    widths = (8, 4)
    assert _columns(widths, cp=2, rank=0).tolist() == [0, 1, 6, 7, 8, 11]
    assert _columns(widths, cp=2, rank=1).tolist() == [2, 3, 4, 5, 9, 10]


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LoomBackend]:
    testing = pytest.importorskip("loom._testing")
    attention = pytest.importorskip("loom.kernels.attention._testing")
    monkeypatch.delenv("SPINDLE_CHECKPOINT_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(tmp_path / "bulletin"))
    config = loom.TrainingConfig(
        microbatch_tokens=6, head_chunk_size=2, activation_checkpointing=None
    )
    with torch.random.fork_rng(devices=[]), attention.reference_attention():
        torch.manual_seed(17)
        model = testing.build_test_gpt_oss(num_adapters=2, max_lora_rank=4)
        with closing(
            LoomBackend(model, config, base_model="tiny", checkpoint_dir=tmp_path)
        ) as trainer:
            trainer.accept_model("a", SPEC)
            yield trainer


def test_policy_update_isolates_slots_and_resumes(backend: LoomBackend) -> None:
    backend.accept_model("b", SPEC)
    with pytest.raises(EngineSaturated):
        backend.accept_model("c", SPEC)
    datum = Datum(
        ModelInput.from_ints([1, 7, 13]),
        {
            "target_tokens": [7, 13, 2],
            "logprobs": [-1000.0, -1000.0, -6.0],
            "advantages": [0.0, 0.0, 1.0],
        },
    )
    a, b = ForwardItem("a", (datum, datum)), ForwardItem("b", (datum,))
    batch = ForwardBatch((b, a), "importance_sampling")
    probe = replace(batch, forward_only=True)
    old_b, old_a = backend.forward_backward(batch)
    logp = old_b.loss_fn_outputs[0]["logprobs"].data[-1]
    assert old_b.metrics["loss:sum"] == pytest.approx(-math.exp(logp + 6.0))
    assert old_a.metrics["loss:sum"] == pytest.approx(2 * old_b.metrics["loss:sum"])
    backend.optim_step(("a",), ADAM)
    new_b, new_a = backend.forward_backward(probe)
    assert new_b.metrics == old_b.metrics
    assert new_a.metrics["loss:sum"] < old_a.metrics["loss:sum"] < 0

    backend.capture_checkpoint("a", "one", destination="step", include_optimizer=True)
    uri = backend.persist_checkpoint("one", "step")

    def next_update() -> list[list[float]]:
        backend.forward_backward(batch)
        (step,) = backend.optim_step(("a",), ADAM)
        assert step.metrics and 0 < step.metrics["grad_norm:mean"] < math.inf
        _, updated = backend.forward_backward(probe)
        return [row["logprobs"].data for row in updated.loss_fn_outputs]

    expected = next_update()
    backend.load_checkpoint("a", uri, restore_optimizer=True)
    assert next_update() == expected


def test_sampler_export_survives_unload(backend: LoomBackend, tmp_path: Path) -> None:
    backend.capture_sampler_snapshot("a", "capture", 7)
    backend.unload_model("a")
    backend.publish_sampler_snapshot("capture")
    path = SnapshotBulletin(tmp_path / "bulletin").resolve(VersionRef("a", 7))
    weights = load_file(path / "adapter_model.safetensors")
    prefix = "base_model.model.model.layers.0.mlp.experts.gate_proj"
    assert weights[f"{prefix}.lora_A.weight"].shape == (1, 4, 64)
    assert weights[f"{prefix}.lora_B.weight"].shape == (4, 64, 4)


def test_partial_failure_fences_trainer(
    backend: LoomBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(backend.trainer, "add_adapter", fail)
    with pytest.raises(BackendFailed, match="out of memory"):
        backend.accept_model("b", SPEC)
    with pytest.raises(BackendFailed, match="restore"):
        backend.unload_model("b")
