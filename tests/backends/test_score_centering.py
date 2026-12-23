"""Compare the native loss gradient to exact finite-action expectations."""

import math

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tinker import Datum, ModelInput, TensorData

from spindle.backends import ForwardBatch, ForwardItem
from spindle.backends.megatron_runtime.common.forward_backward import (
    _loss,
    build_sequence_batches,
    pack_microbatches,
    pad_microbatches,
)
from spindle.backends.score_centering import replay_logprobs, validate_support
from spindle.backends.miles_runtime.data import prepare_batch


def make_batch(targets, q, advantages, *, loss="score_centered_mis", config=None):
    support = [0, 2, 3]
    datum = Datum(
        ModelInput.from_ints([1] * len(targets)),
        {
            "target_tokens": targets,
            "weights": [1.0] * len(targets),
            "advantages": advantages,
            "logprobs": [math.log(q[support.index(t)]) for t in targets],
            "sampling_mask_ids": TensorData(
                data=support * len(targets), dtype="int64", shape=[3 * len(targets)]
            ),
            "sampling_mask_offsets": TensorData(
                data=list(range(0, 3 * len(targets) + 1, 3)),
                dtype="int64",
                shape=[len(targets) + 1],
            ),
            "sampling_mask_logprobs": TensorData(
                data=[math.log(x) for x in q] * len(targets),
                dtype="float32",
                shape=[3 * len(targets)],
            ),
        },
    )
    request = ForwardBatch(
        (ForwardItem("m", (datum,)),),
        loss,
        {"sampling_temperature": 1.0, **(config or {})},
    )
    sequences = build_sequence_batches(
        request, None, max_slots=None, max_seq_length=100
    )
    return pack_microbatches(sequences, max_tokens=100, pad_to_multiple=1)[0]


def native_loss(logits, batch):
    lp, correction, _ = replay_logprobs(logits, batch)
    return _loss(lp, {**batch, "score_correction": correction})[0]


@pytest.mark.parametrize(
    "loss", ["score_centered", "score_centered_tis", "score_centered_mis"]
)
def test_constant_advantage_has_zero_expected_gradient_even_with_masking(loss):
    q = [0.1, 0.3, 0.6]
    batch = make_batch([0, 2, 3], q, q, loss=loss)
    # The sampler almost never chooses token 0; its importance ratio exceeds 5.
    shared = torch.tensor([2.0, 100.0, 0.0, -1.0], requires_grad=True)
    objective = native_loss(shared.expand(3, -1), batch)
    objective.backward()
    torch.testing.assert_close(shared.grad, torch.zeros(4), atol=2e-7, rtol=0)


def test_mis_centering_matches_explicit_weighted_score_gradient():
    q = [0.1, 0.3, 0.6]
    batch = make_batch([0], q, [2.0])
    logits = torch.tensor([[2.0, 100.0, 0.0, -1.0]], requires_grad=True)
    native_loss(logits, batch).backward()
    p = torch.softmax(torch.tensor([2.0, 0.0, -1.0]), 0).tolist()
    ratio = [a / b for a, b in zip(p, q)]
    weights = [r if 0.2 <= r <= 5.0 else 0.0 for r in ratio]
    # Enumerate the weighted scores in the three-action categorical policy.
    expected = []
    for j in range(3):
        score = weights[0] * (float(j == 0) - p[j])
        center = sum(q[k] * weights[k] * (float(k == j) - p[j]) for k in range(3))
        expected.append(-2.0 * (score - center))
    torch.testing.assert_close(logits.grad[0, [0, 2, 3]], torch.tensor(expected))
    assert logits.grad[0, 1] == 0
    # A masked sampled token still contributes the centering correction.
    assert logits.grad.abs().sum() > 0


def test_packing_context_partition_and_dummy_padding_preserve_support():
    q = [0.2, 0.3, 0.5]
    batch = make_batch(
        [0, 2, 3], q, [1.0, -2.0, 3.0], config={"sampling_temperature": 0.7}
    )
    logits = torch.tensor(
        [[1.0, 30.0, 2.0, 3.0], [3.0, 80.0, 4.0, 1.0], [1.0, 55.0, 0.0, 2.0]],
        requires_grad=True,
    )
    native_loss(logits, batch).backward()
    expected = logits.grad.clone()
    order = torch.tensor([2, 0, 1])
    selected = {
        **batch,
        **{
            k: batch[k][order]
            for k in [
                "token_indices",
                "labels",
                "loss_mask",
                "sampling_logprobs",
                "advantages",
            ]
        },
    }
    permuted = logits.detach()[order].requires_grad_()
    native_loss(permuted, selected).backward()
    torch.testing.assert_close(permuted.grad, expected[order])
    (dummy,) = pad_microbatches([], 1, source=batch, dummy_tokens=4)
    dummy_logits = logits.detach().clone().requires_grad_()
    native_loss(dummy_logits, dummy).backward()
    assert torch.count_nonzero(dummy_logits.grad) == 0


def test_extreme_masked_ratio_has_finite_zero_mis_gradient():
    values = torch.tensor([-0.1], requires_grad=True)
    batch = {
        "loss_name": "mis",
        "loss_config": {},
        "loss_mask": torch.ones(1),
        "sampling_logprobs": torch.tensor([-1000.0]),
        "advantages": torch.ones(1),
    }
    loss, _ = _loss(values, batch)
    loss.backward()
    assert loss == 0 and values.grad == 0


def test_rejects_missing_distribution_instead_of_approximating_it():
    datum = Datum(
        ModelInput.from_ints([1]),
        {
            "target_tokens": [2],
            "advantages": [1.0],
            "logprobs": [-1.0],
            "sampling_mask_ids": TensorData(data=[2], dtype="int64", shape=[1]),
            "sampling_mask_offsets": TensorData(data=[0, 1], dtype="int64", shape=[2]),
        },
    )
    request = ForwardBatch(
        (ForwardItem("m", (datum,)),),
        "score_centered_mis",
        {"sampling_temperature": 1.0},
    )
    with pytest.raises(ValueError, match="sampling_mask_logprobs"):
        build_sequence_batches(request, None, max_slots=None, max_seq_length=10)


def _check_vocab_partition(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        batch = make_batch([0, 2], [0.1, 0.3, 0.6], [2.0, -1.0])
        full = torch.tensor(
            [[2.0, 100.0, 0.0, -1.0], [1.0, 20.0, 2.0, 0.0]], requires_grad=True
        )
        native_loss(full, batch).backward()
        shard = full.detach()[:, rank * 2 : rank * 2 + 2].clone().requires_grad_()
        lp, correction, _ = replay_logprobs(shard, batch, tp_rank=rank, tp_size=2)
        loss, _ = _loss(lp, {**batch, "score_correction": correction})
        loss.backward()
        torch.testing.assert_close(shard.grad, full.grad[:, rank * 2 : rank * 2 + 2])
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_gradient_matches_unsharded_reference(tmp_path):
    mp.spawn(_check_vocab_partition, args=(f"file://{tmp_path}/rendezvous",), nprocs=2)


@pytest.mark.parametrize(
    "name", ["mis", "score_centered", "score_centered_tis", "score_centered_mis"]
)
@pytest.mark.parametrize("backend", ["miles", "megatron"])
def test_replay_requires_explicit_temperature_and_support(name, backend):
    datum = Datum(
        ModelInput.from_ints([1]),
        {"target_tokens": [2], "advantages": [1.0], "logprobs": [-1.0]},
    )

    def prepare(config):
        request = ForwardBatch((ForwardItem("m", (datum,)),), name, config)
        if backend == "miles":
            return prepare_batch(request, {"m": 0})
        return build_sequence_batches(request, None, max_slots=None, max_seq_length=10)

    with pytest.raises(ValueError, match="sampling_temperature"):
        prepare({})
    with pytest.raises(ValueError, match="replay tensors"):
        prepare({"sampling_temperature": 0.8})


@pytest.mark.parametrize("target", [0, 1])
def test_exact_support_tis_zero_prob_candidate_stays_finite(target: int) -> None:
    logits = torch.tensor([[0.0, -torch.inf]], dtype=torch.float32, requires_grad=True)
    batch = {
        "token_indices": torch.tensor([0]),
        "labels": torch.tensor([target]),
        "sampling_logprobs": torch.tensor([math.log(0.5)]),
        "sampling_mask_ids": torch.tensor([0, 1]),
        "sampling_mask_offsets": torch.tensor([0, 2]),
        "sampling_mask_logprobs": torch.tensor([math.log(0.5), math.log(0.5)]),
        "loss_name": "score_centered_tis",
        "loss_config": {"sampling_temperature": 1.0, "tis_clip": 2.0},
        "loss_mask": torch.tensor([1.0]),
        "advantages": torch.tensor([1.0]),
    }
    lp, correction, diagnostics = replay_logprobs(logits, batch)
    loss, _ = _loss(lp, {**batch, "score_correction": correction})
    assert torch.isfinite(loss)
    assert torch.isfinite(diagnostics["entropy"]).all()
    loss.backward()
    assert torch.isfinite(logits.grad[:, 0]).all()


@pytest.mark.parametrize(
    ("head_tail", "width"),
    [(True, 129), (False, 4097)],
)
def test_validate_support_rejects_oversized_support_width(
    head_tail: bool, width: int
) -> None:
    ids = list(range(width))
    logq = [-math.log(width)] * width
    inputs = {
        "logprobs": TensorData(data=[-math.log(width)], dtype="float32", shape=[1]),
        "sampling_mask_ids": TensorData(data=ids, dtype="int64", shape=[width]),
        "sampling_mask_offsets": TensorData(data=[0, width], dtype="int64", shape=[2]),
        "sampling_mask_logprobs": TensorData(data=logq, dtype="float32", shape=[width]),
    }
    with pytest.raises(ValueError, match="exceeds limit"):
        validate_support(
            inputs,
            labels=np.array([0], dtype=np.int64),
            weights=np.array([1.0], dtype=np.float32),
            centered=True,
            head_tail=head_tail,
        )


@pytest.mark.parametrize(
    ("q", "scores"),
    [
        ([0.25, 0.25, 0.5], [0.00002, -0.00002, math.log(2)]),
        ([0.1, 0.3, 0.6], [-0.5, 1.25, 0.0]),
        ([1e-50, 0.25, 0.75], [0.0, 0.0, 0.0]),
    ],
)
def test_exact_support_kl_near_and_far_from_sampler(
    q: list[float], scores: list[float]
) -> None:
    batch = make_batch([2], q, [1.0])
    logits = torch.tensor([[scores[0], 10.0, *scores[1:]]], requires_grad=True)
    _, _, diagnostics = replay_logprobs(logits, batch)
    actual = diagnostics["sampler_trainer_kl"]
    logp = torch.tensor(scores, dtype=torch.float64).log_softmax(0)
    sampler = torch.tensor(q, dtype=torch.float64)
    expected = torch.dot(sampler, sampler.log() - logp)
    assert not actual.requires_grad
    assert actual.item() == pytest.approx(expected.item(), rel=1e-6, abs=5e-13)


@pytest.mark.parametrize(
    ("targets", "q", "p", "masked_mass"),
    [
        ([0, 2, 3], [0.01, 0.49, 0.5], [0.49, 0.01, 0.5], 0.5),
        ([0], [0.1, 0.4, 0.5], [0.3, 0.2, 0.5], 0.3),
        ([2], [0.25, 0.25, 0.5], [1e-9, 0.25, 0.75], 1e-9),
    ],
)
def test_mis_gate_diagnostics_separate_sample_and_support_mass(
    targets: list[int], q: list[float], p: list[float], masked_mass: float
) -> None:
    batch = make_batch(targets, q, [1.0] * len(targets), config={"mis_high": 2.0})
    logits = torch.tensor([p[0], 1.0, *p[1:]]).log().repeat(len(targets), 1)
    _, _, metrics = replay_logprobs(logits.requires_grad_(), batch)
    delta = (torch.tensor(p) / torch.tensor(q)).log()[
        [[0, 2, 3].index(t) for t in targets]
    ]
    torch.testing.assert_close(metrics["log_ratio_sq"], delta.square())
    torch.testing.assert_close(
        metrics["mis_masked_high_fraction"], (delta > math.log(2)).float()
    )
    torch.testing.assert_close(metrics["log_ratio_gt_3"], (delta.abs() > 3).float())
    torch.testing.assert_close(
        metrics["mis_masked_fraction"],
        ((delta < math.log(0.2)) | (delta > math.log(2))).float(),
    )
    assert metrics["mis_masked_trainer_mass"].tolist() == pytest.approx(
        [masked_mass] * len(targets), rel=2e-6
    )
    assert all(not values.requires_grad for values in metrics.values())
