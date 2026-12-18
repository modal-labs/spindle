"""Check packing and slot isolation with the Loom CPU reference kernels."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import closing
from pathlib import Path

import pytest
import torch
from tinker import AdamParams, Datum, LoraConfig, ModelInput, TensorData
from torch import nn

from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
from spindle.errors import BackendFailed, EngineSaturated

loom = pytest.importorskip("loom")
pytest.importorskip("loom.kernels.attention._testing")

from spindle.backends.loom_lora import LoomBackend  # noqa: E402
from tests.backends.loom_reference import cpu_models  # noqa: E402

ADAM = AdamParams(learning_rate=0.002)
SPEC = ModelSpec("tiny", "lora", LoraConfig(rank=4, seed=4))


@pytest.fixture
def trainer(tmp_path: Path) -> Generator[tuple[LoomBackend, nn.Module]]:
    with cpu_models("qwen3") as (model, reference):
        config = loom.TrainingConfig(
            microbatch_tokens=8, head_chunk_size=2, activation_checkpointing=None
        )
        with closing(
            LoomBackend(model, config, base_model="tiny", checkpoint_dir=tmp_path)
        ) as backend:
            backend.accept_model("a", SPEC)
            yield backend, reference


def _datum(label: int) -> Datum:
    return Datum(
        model_input=ModelInput.from_ints([10, 18, 21]),
        loss_fn_inputs={"target_tokens": TensorData([4, 3, label], "int64", [3])},
    )


def test_explicit_targets_and_slot_isolation(
    trainer: tuple[LoomBackend, nn.Module],
) -> None:
    backend, reference = trainer
    backend.accept_model("b", ModelSpec("tiny", "lora", LoraConfig(rank=2, seed=9)))
    with pytest.raises(EngineSaturated):
        backend.accept_model("c", SPEC)
    choices = Datum(
        model_input=ModelInput.from_ints([10, 18, 21]),
        loss_fn_inputs={
            "target_tokens": TensorData([3, 3, 6, 9, 1, -100], "int64", [3, 2]),
            "weights": TensorData([0.5, 0.2, 0.0, -1.0, 1.0, 1.0], "float32", [3, 2]),
        },
    )
    a = ForwardItem("a", (choices, _datum(1)))
    b = ForwardItem("b", (_datum(2),))
    out_b, out_a = backend.forward_backward(ForwardBatch((b, a), "cross_entropy"))
    with torch.no_grad():
        scores = reference(torch.tensor([[10, 18, 21]])).logits[0].log_softmax(-1)
    expected = scores[[0, 0, 1, 1, 2], [3, 3, 6, 9, 1]]
    actual = out_a.loss_fn_outputs[0]
    assert actual["logprobs"].shape == [3, 2]
    assert list(actual["logprobs"].data)[:5] == pytest.approx(
        expected.tolist(), abs=2e-6
    )
    assert actual["loss:sum"].data[0] == pytest.approx(
        -0.7 * expected[0].item() + expected[3].item() - expected[4].item(), abs=2e-6
    )
    assert out_b.loss_fn_outputs[0]["logprobs"].data[-1] == pytest.approx(
        scores[2, 2].item(), abs=2e-6
    )
    backend.optim_step(("a",), ADAM)
    probe = ForwardBatch((a, b), "cross_entropy", forward_only=True)
    updated_a, unchanged_b = backend.forward_backward(probe)
    assert updated_a.metrics["loss:sum"] < out_a.metrics["loss:sum"]
    assert unchanged_b.metrics == out_b.metrics
    backend.optim_step(("b",), ADAM)
    backend.unload_model("a")
    backend.accept_model("a", SPEC)
    reset_a, updated_b = backend.forward_backward(probe)
    assert reset_a.metrics == out_a.metrics
    assert updated_b.metrics["loss:sum"] < out_b.metrics["loss:sum"]
    with pytest.raises(ValueError, match="no accumulated gradients"):
        backend.optim_step(("a",), ADAM)


def test_checks_all_documents_before_backward(
    trainer: tuple[LoomBackend, nn.Module],
) -> None:
    backend, _ = trainer
    good = ForwardItem("a", (_datum(3),))
    (first,) = backend.forward_backward(ForwardBatch((good,), "cross_entropy"))
    invalid = ForwardItem("a", (_datum(4), _datum(5), _datum(999)))
    with pytest.raises(ValueError, match="target outside the vocabulary"):
        backend.forward_backward(ForwardBatch((invalid,), "cross_entropy"))
    (step,) = backend.optim_step(("a",), ADAM)
    backend.unload_model("a")
    backend.accept_model("a", SPEC)
    (clean,) = backend.forward_backward(ForwardBatch((good,), "cross_entropy"))
    assert clean.metrics == first.metrics
    assert backend.optim_step(("a",), ADAM) == (step,)


def test_partial_adapter_failure_fences_trainer(
    trainer: tuple[LoomBackend, nn.Module], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = trainer

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(backend.trainer, "add_adapter", fail)
    with pytest.raises(BackendFailed, match="out of memory"):
        backend.accept_model("b", SPEC)
    with pytest.raises(BackendFailed, match="restore"):
        backend.unload_model("b")
