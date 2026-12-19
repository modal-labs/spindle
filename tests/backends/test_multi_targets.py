import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tinker import Datum, ModelInput, TensorData

from spindle.backends.candidate_logprobs import PackedCandidateCrossEntropy
from spindle.backends.contract import ForwardBatch, ForwardItem
from spindle.backends.miles_runtime.data import (
    build_outputs,
    pad_slot_rows,
    prepare_batch,
)
from spindle.backends.miles_runtime.targets import install_multi_target_hooks
from spindle.tensor_data import ArrayTensorData, densify_tensor_values


def datum(targets, weights=None):
    targets = torch.tensor(targets)
    inputs = {
        "target_tokens": TensorData(
            data=targets.flatten().tolist(), dtype="int64", shape=list(targets.shape)
        )
    }
    if weights is not None:
        weights = torch.tensor(weights)
        inputs["weights"] = TensorData(
            data=weights.flatten().tolist(), dtype="float32", shape=list(weights.shape)
        )
    return Datum(model_input=ModelInput.from_ints([1, 2, 3]), loss_fn_inputs=inputs)


def test_mixed_shapes_alignment_and_outputs():
    batch = ForwardBatch(
        items=(
            ForwardItem(
                "a",
                (
                    datum([7, 8, 9]),
                    datum([[2, 4], [3, 5], [4, 6]]),
                    datum([[2], [3], [4]]),
                ),
            ),
        ),
        loss_fn="cross_entropy",
        loss_fn_config={},
    )
    prepared = prepare_batch(batch, {"a": 0}, sequence_alignment=8)
    rows = [row for _, row in prepared.slot_rows]
    assert len(rows) == 3  # Candidate labels do not duplicate model inputs.
    assert all(len(row["tokens"]) == 8 and row["target_len"] == 7 for row in rows)
    assert rows[0]["tokens"][:3].tolist() == [1, 2, 3]
    assert rows[1]["target_tokens"][:3].tolist() == [[2, 4], [3, 5], [4, 6]]
    assert rows[1]["weights"].tolist() == [[1.0, 1.0]] * 3 + [[0.0, 0.0]] * 4
    padded = pad_slot_rows(prepared.slot_rows, 4)
    assert len(padded) == 4 and padded[-1][1]["weights"].tolist() == [0.0]
    raw = [
        {"loss": 1, "logprobs": [-1.0] * 7},
        {"loss": 2, "logprobs": [[-2.0, -3.0]] * 7},
        {"loss": 3, "logprobs": [[-4.0]] * 7},
    ]
    (output,) = build_outputs(batch, prepared, raw)
    assert [record["logprobs"].shape for record in output.loss_fn_outputs] == [
        [3],
        [3, 2],
        [3, 1],
    ]
    assert output.loss_fn_outputs[1]["logprobs"].data == [-2.0, -3.0] * 3
    assert output.metrics["tokens:sum"] == 9


@pytest.mark.parametrize(
    "targets,weights",
    [([[2, 4], [3, 5], [4, 6]], [1, 1, 1]), ([2, 3, 4], [[1], [1], [1]])],
)
def test_weights_must_match_target_shape(targets, weights):
    batch = ForwardBatch(
        items=(ForwardItem("a", (datum(targets, weights),)),),
        loss_fn="cross_entropy",
        loss_fn_config={},
    )
    with pytest.raises(ValueError, match="weights must have shape"):
        prepare_batch(batch, {"a": 0})


@pytest.mark.parametrize(
    "shape,data",
    [([3, 0], []), ([3, 1, 1], [2, 3, 4]), ([2, 2], [2, 3, 4, 5])],
)
def test_invalid_target_shape(shape, data):
    value = datum([2, 3, 4])
    value.loss_fn_inputs["target_tokens"] = TensorData(
        data=data, dtype="int64", shape=shape
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    with pytest.raises(ValueError, match="target_tokens"):
        prepare_batch(batch, {"a": 0})


@pytest.mark.parametrize("nested", [False, True])
def test_candidate_scores_and_gradients_share_logits(nested):
    torch.manual_seed(17)
    targets = [
        torch.tensor([2, 3, 4]),
        torch.tensor([[1, 4], [2, 5], [3, 6]]),
        torch.tensor([[2], [3], [4]]),
    ]
    if not nested:
        targets = [target[:, 0] if target.ndim == 2 else target for target in targets]
    weights = [
        torch.arange(1, target.numel() + 1).reshape(target.shape).float()
        for target in targets
    ]
    masks = [torch.tensor([1, 1, 0])] * 3
    batch = {"target_tokens": targets, "loss_masks": masks}
    logits = torch.randn(3, 3, 8, requires_grad=True)
    reference_logits = logits.detach().clone().requires_grad_()
    calls = []

    def single_target(args, column_batch, supplied_logits):
        assert supplied_logits is logits
        calls.append(supplied_logits)
        return [
            row.log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)
            for row, target in zip(
                supplied_logits, column_batch["target_tokens"], strict=True
            )
        ]

    losses = SimpleNamespace(
        _target_logprobs=single_target,
        _response_masks=lambda batch, _: batch["loss_masks"],
    )
    install_multi_target_hooks(losses)
    scores = losses._target_logprobs(None, batch, logits)
    expanded_masks = losses._response_masks(batch, scores)
    loss = -sum(
        (score * weight * mask).sum()
        for score, weight, mask in zip(scores, weights, expanded_masks, strict=True)
    )
    expected_loss = 0
    for row, target, weight, mask, actual in zip(
        reference_logits, targets, weights, masks, scores, strict=True
    ):
        index = target if target.ndim == 2 else target[:, None]
        expected = row.log_softmax(-1).gather(-1, index)
        if target.ndim == 1:
            expected = expected.squeeze(-1)
        else:
            mask = mask[:, None]
        torch.testing.assert_close(actual, expected)
        expected_loss -= (expected * weight * mask).sum()
    loss.backward()
    expected_loss.backward()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(logits.grad, reference_logits.grad)
    assert len(calls) == (2 if nested else 1)


@pytest.mark.parametrize("v020_args", [False, True])
@pytest.mark.parametrize("context_parallel_size", [1, 2])
@pytest.mark.parametrize("widths", [(3, 3, None), (3, 2, 1), (3, 2, None), (1, 1, 1)])
def test_candidate_columns_share_one_softmax_pass(
    context_parallel_size, widths, v020_args
):
    torch.manual_seed(5)
    targets = [
        torch.tensor([[1, 4, 6], [2, 5, 0]]),
        torch.tensor([[3, 3, 7], [6, 1, 2]]),
        torch.tensor([5, 2]),  # DP padding adds a 1-D row
    ]
    targets = [
        (target[:, None] if target.ndim == 1 else target)[:, :width]
        if width is not None
        else target
        for target, width in zip(targets, widths, strict=True)
    ]
    logits = torch.randn(3, 2, 8, requires_grad=True)
    reference_logits = logits.detach().clone().requires_grad_()
    calls = []

    def single_target(args, batch, supplied_logits):
        # Miles splices targets after the prompt and scores the response rows.
        calls.append(batch["target_tokens"])
        scores = []
        for row, tokens, target in zip(
            supplied_logits,
            batch["unconcat_tokens"],
            batch["target_tokens"],
            strict=True,
        ):
            labels = torch.cat([tokens[: len(tokens) - len(target)], target])
            scores.append(
                math_utils.compute_log_probs(
                    row.float().clone(), labels[-len(target) :], None
                )
            )
        return scores

    def single_label_log_probs(logits, tokens, group):
        return logits.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)

    math_utils = SimpleNamespace(compute_log_probs=single_label_log_probs)
    losses = SimpleNamespace(
        _target_logprobs=single_target,
        _response_masks=lambda batch, _: batch["loss_masks"],
    )
    install_multi_target_hooks(losses, math_utils)
    parallel = {"context_parallel_size": context_parallel_size}
    args = SimpleNamespace(
        allgather_cp=False,
        true_on_policy_mode=False,
        # Miles v0.2.0 keeps parallel sizes under args.backend.
        **({"backend": SimpleNamespace(**parallel)} if v020_args else parallel),
    )
    batch = {
        "unconcat_tokens": [
            torch.cat([torch.tensor([9]), t[:, 0] if t.ndim == 2 else t])
            for t in targets
        ],
        "target_tokens": targets,
    }
    scores = losses._target_logprobs(args, batch, logits)
    joint = context_parallel_size == 1 or None not in widths
    assert len(calls) == (1 if joint else max(width or 1 for width in widths))
    assert [score.shape for score in scores] == [target.shape for target in targets]
    weights = [torch.randn(target.shape) for target in targets]
    sum(
        (score * weight).sum() for score, weight in zip(scores, weights, strict=True)
    ).backward()
    expected_loss = 0
    for row, target, weight, score in zip(
        reference_logits, targets, weights, scores, strict=True
    ):
        expected = row.log_softmax(-1).gather(
            -1, target if target.ndim == 2 else target[:, None]
        )
        if target.ndim == 1:
            expected = expected.squeeze(-1)
        torch.testing.assert_close(score, expected)
        expected_loss = expected_loss + (expected * weight).sum()
    expected_loss.backward()
    torch.testing.assert_close(logits.grad, reference_logits.grad)


def test_miles_v012_masks_and_outputs_keep_candidate_columns():
    def single_target(args, batch, logits):
        return [target.float() for target in batch["target_tokens"]]

    def gather(args, batch, log_probs, per_datum_losses):
        assert all(log_prob.ndim == 1 for log_prob in log_probs)
        return [
            {"sample_index": index, "logprobs": log_prob, "loss": loss}
            for index, (log_prob, loss) in enumerate(
                zip(log_probs, per_datum_losses, strict=True)
            )
        ]

    losses = SimpleNamespace(
        _target_logprobs=single_target,
        _local_response_masks=lambda args, batch, _: batch["loss_masks"],
        _gather_per_datum_outputs=gather,
    )
    install_multi_target_hooks(losses)
    targets = [torch.tensor([1, 2]), torch.tensor([[3, 4], [5, 6]])]
    batch = {"target_tokens": targets, "loss_masks": [torch.ones(2)] * 2}
    scores = losses._target_logprobs(None, batch, None)
    masks = losses._local_response_masks(None, batch, scores)
    assert [mask.shape for mask in masks] == [(2,), (2, 1)]
    outputs = losses._gather_per_datum_outputs(None, batch, scores, [1.0, 2.0])
    torch.testing.assert_close(outputs[0]["logprobs"], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(
        outputs[1]["logprobs"], torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    )
    assert [output["loss"] for output in outputs] == [1.0, 2.0]


def test_reported_1631_by_five_targets_use_one_prompt():
    value = Datum(
        model_input=ModelInput.from_ints([1] * 1631),
        loss_fn_inputs={
            "target_tokens": TensorData(
                data=[2, 3, 4, 5, 6] * 1631, dtype="int64", shape=[1631, 5]
            ),
        },
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    prepared = prepare_batch(batch, {"a": 0})
    assert len(prepared.slot_rows) == 1
    _, row = prepared.slot_rows[0]
    assert len(row["tokens"]) == 1632
    assert row["target_len"] == 1631
    assert row["target_tokens"][-1].tolist() == [2, 3, 4, 5, 6]


@pytest.mark.parametrize("loss_fn", ["importance_sampling", "ppo", "cispo", "dro"])
def test_multi_target_rl_inputs_keep_candidate_dimension(loss_fn):
    value = datum([[2, 4], [3, 5], [4, 6]])
    for name in ("advantages", "logprobs"):
        value.loss_fn_inputs[name] = TensorData(
            data=[0.5] * 6, dtype="float32", shape=[3, 2]
        )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn=loss_fn, loss_fn_config={}
    )
    prepared = prepare_batch(batch, {"a": 0}, sequence_alignment=8)
    _, row = prepared.slot_rows[0]
    for name in ("advantages", "sampling_logprobs"):
        assert row[name].tolist() == [[0.5, 0.5]] * 3 + [[0.0, 0.0]] * 4


def test_sampling_support_requires_all_candidate_targets():
    value = datum([[2, 4], [3, 5], [4, 6]])
    value.loss_fn_inputs.update(
        sampling_mask_ids=TensorData(data=[4, 6], dtype="int64", shape=[2]),
        sampling_mask_offsets=TensorData(data=[0, 0, 0, 2], dtype="int64", shape=[4]),
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    assert len(prepare_batch(batch, {"a": 0}).slot_rows) == 1
    value.loss_fn_inputs["sampling_mask_ids"] = TensorData(
        data=[4, 7], dtype="int64", shape=[2]
    )
    with pytest.raises(ValueError, match="each sampling support"):
        prepare_batch(batch, {"a": 0})


def test_sdk_sparse_encoding_of_mostly_zero_2d_inputs():
    # The SDK stores 2-D target_tokens and weights as CSR when most entries are
    # zero, which is the usual shape: unweighted prompt positions.
    targets = torch.zeros(8, 2, dtype=torch.int64)
    targets[-1] = torch.tensor([4, 6])
    weights = torch.zeros(8, 2)
    weights[-1] = torch.tensor([0.5, 1.0])
    value = Datum(
        model_input=ModelInput.from_ints([1] * 8),
        loss_fn_inputs={"target_tokens": targets, "weights": weights},
    )
    assert all(
        value.loss_fn_inputs[name].sparse_crow_indices is not None
        for name in ("target_tokens", "weights")
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    _, row = prepare_batch(batch, {"a": 0}).slot_rows[0]
    assert row["target_tokens"].tolist() == targets.tolist()
    assert row["weights"].tolist() == weights.tolist()


def test_sparse_row_pointers_must_cover_values():
    value = datum([2, 3, 4])
    value.loss_fn_inputs["weights"] = TensorData(
        data=[1.0],
        dtype="float32",
        shape=[3, 2],
        sparse_crow_indices=[0, 1, 1],
        sparse_col_indices=[0],
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    with pytest.raises(ValueError, match="row pointers"):
        prepare_batch(batch, {"a": 0})


@pytest.mark.parametrize(
    "crow,columns,values",
    [
        ([0, 1, 1, 1], [2], [1.0]),
        ([0, 1, 1, 1], [-1], [1.0]),
        ([0, 2, 1, 2], [0, 1], [1.0, 2.0]),
        ([0, 1, 1, 1], [0, 1], [1.0]),
    ],
)
def test_invalid_csr_cannot_silently_move_values_between_rows(crow, columns, values):
    value = datum([[2, 4], [3, 5], [4, 6]])
    value.loss_fn_inputs["weights"] = TensorData(
        data=values,
        dtype="float32",
        shape=[3, 2],
        sparse_crow_indices=crow,
        sparse_col_indices=columns,
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    with pytest.raises(ValueError, match="CSR TensorData"):
        prepare_batch(batch, {"a": 0})


def test_csr_duplicate_columns_follow_tensor_densification():
    sparse = torch.sparse_csr_tensor(
        torch.tensor([0, 2, 2, 3]),
        torch.tensor([1, 1, 0]),
        torch.tensor([0.25, 0.5, 1.0]),
        size=(3, 2),
    )
    value = datum([[2, 4], [3, 5], [4, 6]])
    value.loss_fn_inputs["weights"] = TensorData(
        data=sparse.values().tolist(),
        dtype="float32",
        shape=[3, 2],
        sparse_crow_indices=sparse.crow_indices().tolist(),
        sparse_col_indices=sparse.col_indices().tolist(),
    )
    batch = ForwardBatch(
        items=(ForwardItem("a", (value,)),), loss_fn="cross_entropy", loss_fn_config={}
    )
    _, row = prepare_batch(batch, {"a": 0}).slot_rows[0]
    assert row["weights"].tolist() == sparse.to_dense().tolist()


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("backward", [True, False])
def test_packed_cross_entropy_matches_reference_for_mixed_widths_and_duplicates(
    logits_dtype: torch.dtype, temperature: float, backward: bool
) -> None:
    torch.manual_seed(19)
    # 3 datums: 2D width=4 (with duplicate ID + -100), 2D width=2, 1D padding row
    total_lengths = [5, 4, 2]
    response_lengths = [4, 3, 1]
    targets = [
        torch.tensor(
            [[1, 1, 5, -100], [2, 6, 3, 0], [4, 7, 2, 1], [0, 3, 5, 7]],
            dtype=torch.long,
        ),
        torch.tensor([[3, 5], [1, 2], [6, 0]], dtype=torch.long),
        torch.tensor([4], dtype=torch.long),
    ]
    weights = [
        torch.tensor(
            [
                [0.3, 0.2, 0.5, 9.0],
                [0.1, 0.4, 0.2, 0.3],
                [0.5, 0.0, 0.5, 0.0],
                [0.25] * 4,
            ],
            dtype=torch.float32,
        ),
        torch.tensor([[0.6, 0.4], [0.0, 1.0], [0.5, 0.5]], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
    ]
    masks = [
        torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32),
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
    ]
    total_t = sum(total_lengths)
    vocab = 8
    logits = torch.randn(1, total_t, vocab, dtype=logits_dtype, requires_grad=backward)
    ref_logits = logits.detach().clone().requires_grad_(backward)

    called_fallback = []

    def fallback_ce(*a, **kw):
        called_fallback.append(True)
        raise AssertionError("expected packed fast path")

    parallel_state = SimpleNamespace(
        tp=SimpleNamespace(group=None, size=1, rank=0),
        cp=SimpleNamespace(group=None, size=1, rank=0),
    )
    losses = SimpleNamespace(
        _target_logprobs=lambda *a, **kw: None,
        _local_response_masks=lambda *a, **kw: None,
        _local_response_values=lambda *a, **kw: None,
        _gather_per_datum_outputs=lambda *a, **kw: None,
        get_parallel_state=lambda: parallel_state,
        cross_entropy_loss_function=fallback_ce,
        TINKER_LOSS_FUNCTIONS={"cross_entropy": fallback_ce},
    )
    install_multi_target_hooks(losses)
    args = SimpleNamespace(
        backend=SimpleNamespace(context_parallel_size=1),
        qkv_format="thd",
        allgather_cp=False,
        true_on_policy_mode=False,
        rollout_temperature=temperature,
        log_probs_chunk_size=3,
    )
    batch = {
        "target_tokens": targets,
        "loss_weights": weights,
        "loss_masks": masks,
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "sample_indices": [10, 20, 30],
    }

    ctx = torch.enable_grad() if backward else torch.no_grad()
    with ctx:
        loss, info = losses.TINKER_LOSS_FUNCTIONS["cross_entropy"](
            args, batch, logits, None
        )
    assert not called_fallback

    expected_total = torch.tensor(0.0, dtype=torch.float32)
    expected_per_datum = []
    offset = 0
    for t_arr, w_arr, m_arr, tot, resp in zip(
        targets, weights, masks, total_lengths, response_lengths, strict=True
    ):
        end = offset + tot - 1
        row_logits = ref_logits[0, end - resp : end].float() / temperature
        lp_full = row_logits.log_softmax(dim=-1)
        idx = t_arr if t_arr.ndim == 2 else t_arr[:, None]
        invalid = idx < 0
        gathered = lp_full.gather(-1, idx.masked_fill(invalid, 0)).masked_fill(
            invalid, 0.0
        )
        if t_arr.ndim == 1:
            gathered = gathered.squeeze(-1)
            eff_w = w_arr * m_arr
        else:
            eff_w = (w_arr * m_arr[:, None]).masked_fill(invalid, 0.0)
        datum_loss = -(gathered * eff_w).sum()
        expected_total = expected_total + datum_loss
        expected_per_datum.append((gathered, datum_loss))
        offset += tot

    atol = 1e-4 if logits_dtype == torch.float32 else 5e-3
    rtol = 1e-4 if logits_dtype == torch.float32 else 5e-3
    torch.testing.assert_close(loss, expected_total, atol=atol, rtol=rtol)
    assert [d["sample_index"] for d in info["per_datum"]] == [10, 20, 30]
    for actual, (exp_lp, exp_loss) in zip(
        info["per_datum"], expected_per_datum, strict=True
    ):
        assert actual["logprobs"].shape == exp_lp.shape
        torch.testing.assert_close(
            actual["logprobs"], exp_lp.detach(), atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            actual["loss"], exp_loss.detach(), atol=atol, rtol=rtol
        )

    if backward:
        (loss * 2.5).backward()
        (expected_total * 2.5).backward()
        torch.testing.assert_close(logits.grad, ref_logits.grad, atol=atol, rtol=rtol)


def test_single_sync_gather_avoids_per_column_loop() -> None:
    legacy_calls: list[bool] = []

    def legacy_gather(*a: object, **kw: object) -> list[dict[str, object]]:
        legacy_calls.append(True)
        raise AssertionError("should use single-sync path instead of per-column loop")

    parallel_state = SimpleNamespace(
        cp=SimpleNamespace(group=None, size=1, rank=0),
    )
    losses = SimpleNamespace(
        _target_logprobs=lambda args, batch, logits: [
            t.float() for t in batch["target_tokens"]
        ],
        _local_response_masks=lambda args, batch, _: batch["loss_masks"],
        _local_response_values=lambda args, batch, values: values,
        _gather_per_datum_outputs=legacy_gather,
        get_parallel_state=lambda: parallel_state,
    )
    install_multi_target_hooks(losses)
    lps = [torch.randn(4, 512), torch.randn(3), torch.randn(2, 128)]
    datum_losses = [torch.tensor([1.5]), torch.tensor(0.0), torch.tensor(2.25)]
    batch = {
        "target_tokens": [
            torch.zeros(4, 512, dtype=torch.long),
            torch.zeros(3, dtype=torch.long),
            torch.zeros(2, 128, dtype=torch.long),
        ],
        "sample_indices": [0, 1, 2],
        "response_lengths": [4, 3, 2],
    }
    outputs = losses._gather_per_datum_outputs(None, batch, lps, datum_losses)
    assert not legacy_calls
    for out, lp, loss_val in zip(outputs, lps, datum_losses, strict=True):
        torch.testing.assert_close(out["logprobs"], lp)
        torch.testing.assert_close(out["loss"], loss_val.reshape(()))


def test_single_sync_gather_reassembles_across_cp_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate CP=2 rank 0 owning positions [0, 2] and rank 1 owning [1, 3].
    full_lp = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    reduced_buffers: list[torch.Tensor] = []

    def fake_all_reduce(tensor: torch.Tensor, group: object = None) -> None:
        reduced_buffers.append(tensor.clone())
        # Add rank 1's contribution (loss=3.0 and rows [1, 3]).
        rank1 = torch.zeros_like(tensor)
        rank1[0] = 3.0
        r1_lp = rank1[1:].reshape(4, 5)
        r1_lp[1] = full_lp[1]
        r1_lp[3] = full_lp[3]
        tensor.add_(rank1)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    parallel_state = SimpleNamespace(cp=SimpleNamespace(group="cp", size=2, rank=0))
    losses = SimpleNamespace(
        _target_logprobs=lambda *a: [],
        _local_response_masks=lambda *a: [],
        _local_response_values=lambda args, batch, vals: [
            v[torch.tensor([0, 2])] for v in vals
        ],
        _gather_per_datum_outputs=lambda *a: (_ for _ in ()).throw(
            AssertionError("legacy")
        ),
        get_parallel_state=lambda: parallel_state,
    )
    install_multi_target_hooks(losses)
    batch = {
        "target_tokens": [torch.zeros(4, 5, dtype=torch.long)],
        "sample_indices": [7],
        "response_lengths": [4],
    }
    outputs = losses._gather_per_datum_outputs(
        None, batch, [full_lp[[0, 2]]], [torch.tensor(1.5)]
    )
    assert len(reduced_buffers) == 1
    assert outputs[0]["sample_index"] == 7
    torch.testing.assert_close(outputs[0]["logprobs"], full_lp)
    torch.testing.assert_close(outputs[0]["loss"], torch.tensor(4.5))


@pytest.mark.parametrize(
    ("reason", "extra_args", "logits_dtype", "resp_override", "targets_override"),
    [
        ("fp16", {}, torch.float16, None, None),
        ("fused", {"log_probs_backend": "fused"}, torch.float32, None, None),
        (
            "score_centering",
            {"loss_type": "score_centering"},
            torch.float32,
            None,
            None,
        ),
        ("recompute", {"recompute_loss_function": True}, torch.float32, None, None),
        ("bad_layout", {}, torch.float32, [6], None),
        ("zero_width", {}, torch.float32, None, [torch.empty(2, 0, dtype=torch.long)]),
    ],
)
def test_packed_cross_entropy_falls_back_on_unsupported_configs(
    reason: str,
    extra_args: dict[str, object],
    logits_dtype: torch.dtype,
    resp_override: list[int] | None,
    targets_override: list[torch.Tensor] | None,
) -> None:
    fallback_calls: list[str] = []

    def fallback_ce(
        args: object, batch: object, logits: object, _: object
    ) -> tuple[torch.Tensor, dict[str, object]]:
        fallback_calls.append(reason)
        return torch.tensor(0.0), {"loss": torch.tensor(0.0), "per_datum": []}

    parallel_state = SimpleNamespace(
        tp=SimpleNamespace(group=None, size=1, rank=0),
        cp=SimpleNamespace(group=None, size=1, rank=0),
    )
    losses = SimpleNamespace(
        _target_logprobs=lambda *a: [],
        _local_response_masks=lambda *a: [],
        _local_response_values=lambda *a: [],
        _gather_per_datum_outputs=lambda *a: [],
        get_parallel_state=lambda: parallel_state,
        cross_entropy_loss_function=fallback_ce,
        TINKER_LOSS_FUNCTIONS={"cross_entropy": fallback_ce},
    )
    install_multi_target_hooks(losses)
    args = SimpleNamespace(
        context_parallel_size=1,
        qkv_format="thd",
        allgather_cp=False,
        true_on_policy_mode=False,
        **extra_args,
    )
    batch = {
        "target_tokens": targets_override
        or [torch.tensor([[1, 2], [3, 4]], dtype=torch.long)],
        "loss_weights": [torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)],
        "loss_masks": [torch.ones(2, dtype=torch.float32)],
        "total_lengths": [3],
        "response_lengths": resp_override or [2],
        "sample_indices": [0],
    }
    logits = torch.randn(1, 3, 8, dtype=logits_dtype)
    losses.TINKER_LOSS_FUNCTIONS["cross_entropy"](args, batch, logits, None)
    assert fallback_calls == [reason]


def test_packed_cross_entropy_refuses_v011_without_parallel_state_under_distributed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback_calls: list[bool] = []

    def fallback_ce(*a: object) -> tuple[torch.Tensor, dict[str, object]]:
        fallback_calls.append(True)
        return torch.tensor(0.0), {"loss": torch.tensor(0.0), "per_datum": []}

    # Miles v0.1.1 shape: no get_parallel_state on tinker_losses.
    losses = SimpleNamespace(
        _target_logprobs=lambda *a: [],
        _response_masks=lambda *a: [],
        cross_entropy_loss_function=fallback_ce,
        TINKER_LOSS_FUNCTIONS={"cross_entropy": fallback_ce},
    )
    install_multi_target_hooks(losses)
    # Also ensure an installed but uninitialized miles parallel module falls back cleanly.
    fake_parallel = SimpleNamespace(
        get_parallel_state=lambda: (_ for _ in ()).throw(
            AssertionError("uninitialized")
        )
    )
    monkeypatch.setitem(
        sys.modules, "miles.backends.training_utils.parallel", fake_parallel
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    args = SimpleNamespace(context_parallel_size=1, qkv_format="thd")
    batch = {
        "target_tokens": [torch.tensor([[1, 2]], dtype=torch.long)],
        "loss_weights": [torch.tensor([[0.5, 0.5]], dtype=torch.float32)],
        "loss_masks": [torch.ones(1, dtype=torch.float32)],
        "total_lengths": [2],
        "response_lengths": [1],
        "sample_indices": [0],
    }
    logits = torch.randn(1, 2, 8, dtype=torch.float32)
    losses.TINKER_LOSS_FUNCTIONS["cross_entropy"](args, batch, logits, None)
    assert fallback_calls == [True]


def test_packed_cross_entropy_bf16_large_grad_scale_and_out_of_vocab() -> None:
    torch.manual_seed(7)
    logits = torch.randn(1, 3, 6, dtype=torch.bfloat16, requires_grad=True)
    ref_logits = logits.detach().clone().requires_grad_(True)
    targets = torch.tensor([[1, 99, -100], [2, 4, 0]], dtype=torch.long)
    weights = torch.tensor([[0.5, 9.0, 9.0], [0.25, 0.75, 0.0]], dtype=torch.float32)
    row_indices = torch.tensor([0, 1], dtype=torch.long)
    datum_ids = torch.tensor([0, 0], dtype=torch.long)

    loss, _, lps = PackedCandidateCrossEntropy.apply(
        logits, row_indices, targets, weights, datum_ids, 1, None, 1.0, 1
    )
    # 257.0 loses precision if cast to bf16 before multiplying; FP32 chunk scaling avoids bias.
    (loss * 257.0).backward()

    ref_lp = ref_logits[0, :2].float().log_softmax(dim=-1)
    invalid = (targets < 0) | (targets >= 6)
    exp_lp = ref_lp.gather(-1, targets.masked_fill(invalid, 0)).masked_fill(
        invalid, 0.0
    )
    exp_loss = -(exp_lp * weights.masked_fill(invalid, 0.0)).sum()
    (exp_loss * 257.0).backward()

    torch.testing.assert_close(lps, exp_lp.detach(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(logits.grad, ref_logits.grad, atol=2.5, rtol=1e-2)


def test_csr_duplicate_columns_do_not_overflow_compact_int16_array() -> None:
    td = ArrayTensorData.from_array(
        np.array([20000, 20000], dtype=np.int16),
        dtype="int64",
        shape=[1, 2],
        sparse_crow_indices=np.array([0, 2], dtype=np.int64),
        sparse_col_indices=np.array([0, 0], dtype=np.int64),
    )
    dense = densify_tensor_values(td)
    assert dense.dtype == np.int64
    assert dense.tolist() == [40000, 0]
