"""Check multi-client normalization, parallel gradients, and the Miles boundary."""

import importlib
import math
import sys
import types as pytypes
from argparse import Namespace
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tinker import Datum, ModelInput, TensorData

from spindle.backends import ForwardBatch, ForwardItem
from spindle.backends.miles_runtime.data import (
    build_outputs,
    pad_slot_rows,
    prepare_batch,
)
from spindle.backends.miles_runtime.replay_data import (
    add_replay_to_train_data,
    validate_row_limits,
)
from spindle.backends.miles_runtime.runtime import _loss_mask
from spindle.backends.miles_runtime.score_centering import (
    _full_rollout_logprobs,
    install_losses,
    loss_function,
    validate_score_centering_runtime,
)
from tests.replay.test_hooks import miles as miles


def tensor(values, dtype="float32"):
    return TensorData(data=values, dtype=dtype, shape=[len(values)])


def datum(target=2, weight=0.25, advantage=2.0):
    return Datum(
        ModelInput.from_ints([1, target]),
        {
            "target_tokens": tensor([target, 3], "int64"),
            "weights": tensor([weight, 0.0]),
            "advantages": tensor([advantage, 0.0]),
            "logprobs": tensor([math.log(0.3 if target == 2 else 0.1), 0.0]),
            "sampling_mask_ids": tensor([0, 2, 3], "int64"),
            "sampling_mask_offsets": tensor([0, 3, 3], "int64"),
            "sampling_mask_logprobs": tensor([math.log(q) for q in [0.1, 0.3, 0.6]]),
        },
    )


def batch_from_rows(rows, loss="score_centered_mis"):
    datums = [row for _, row in rows]
    result = {
        "unconcat_tokens": [torch.tensor(row["tokens"]) for row in datums],
        "target_tokens": [row["target_tokens"] for row in datums],
        "loss_weights": [row["weights"] for row in datums],
        "loss_masks": [_loss_mask(row) for row in datums],
        "advantages": [row["advantages"] for row in datums],
        "rollout_log_probs": [row["sampling_logprobs"] for row in datums],
        "total_lengths": [len(row["tokens"]) for row in datums],
        "response_lengths": [row["target_len"] for row in datums],
        "sample_indices": list(range(len(datums))),
        "loss_fn": loss,
        "loss_fn_config": {"sampling_temperature": 0.7},
    }
    add_replay_to_train_data(result, datums)
    return result


def processors(cp=None, tp=None, indices=None):
    cp = cp or SimpleNamespace(size=1)
    tp = tp or SimpleNamespace(size=1, rank=0, group=None)

    def chunks(logits, **kwargs):
        offset = 0
        for tokens, length in zip(
            kwargs["unconcat_tokens"], kwargs["response_lengths"], strict=True
        ):
            selected = list(range(length)) if indices is None else indices(length)
            chunk = logits[0, offset : offset + len(selected)]
            offset += len(selected)
            yield chunk, tokens[torch.tensor(selected, dtype=torch.long)], selected

    return SimpleNamespace(
        get_parallel_state=lambda: SimpleNamespace(cp=cp, tp=tp),
        _iter_response_chunks=chunks,
    )


def evaluate(batch, logits, proc=None):
    return loss_function(
        Namespace(vocab_size=4, true_on_policy_mode=False),
        batch,
        logits,
        None,
        processors=proc or processors(),
    )


@pytest.mark.parametrize(
    "name", ["mis", "score_centered", "score_centered_tis", "score_centered_mis"]
)
def test_multi_lora_client_weights_and_masked_target_gradient(name):
    request = ForwardBatch(
        (ForwardItem("b", (datum(0, 0.125, -1.0),)), ForwardItem("a", (datum(),))),
        name,
        {"sampling_temperature": 0.7},
    )
    prepared = prepare_batch(request, {"a": 0, "b": 1}, sequence_alignment=4)
    assert prepared.locations == ((1, 0), (0, 0))
    batch = batch_from_rows(prepared.slot_rows, name)
    logits = torch.tensor([[[2.0, 100.0, 0.0, -1.0]] * 6], requires_grad=True)
    loss, outputs = evaluate(batch, logits)
    loss.backward()
    q = torch.tensor([0.1, 0.3, 0.6])
    p = torch.softmax(torch.tensor([2.0, 0.0, -1.0]) / 0.7, 0)
    ratios = p / q
    if name == "score_centered":
        w = torch.ones_like(p)
    elif name == "score_centered_tis":
        w = ratios.clamp(max=2.0)
    else:
        w = torch.where((ratios >= 0.2) & (ratios <= 5), ratios, 0)
    scores = torch.eye(3) - p[None, :]
    center = (q[:, None] * w[:, None] * scores).sum(0) if name != "mis" else 0
    for row, target, weight, advantage in [(0, 1, 0.25, 2.0), (3, 0, 0.125, -1.0)]:
        expected = -weight * advantage * (w[target] * scores[target] - center) / 0.7
        torch.testing.assert_close(logits.grad[0, row, [0, 2, 3]], expected)
    assert torch.count_nonzero(logits.grad[0, [1, 2, 4, 5]]) == 0
    assert torch.count_nonzero(logits.grad[..., 1]) == 0
    raw = [
        {**record, "logprobs": record["logprobs"].tolist()}
        for record in outputs["per_datum"]
    ]
    final = build_outputs(request, prepared, raw)
    assert len(final) == 2
    if name == "score_centered_mis":
        assert final[0].metrics["mis_masked_high_fraction:mean"] == 1
        assert final[1].metrics["mis_masked_high_fraction:mean"] == 0
        for result in final:
            assert result.metrics["mis_masked_trainer_mass:mean"] == pytest.approx(
                p[w == 0].sum().item()
            )
    for result in final:
        assert result.metrics["tokens:sum"] == 1
        assert "entropy:sum" in result.metrics
        assert len(result.loss_fn_outputs[0]["logprobs"].data) == 2


def test_dp_padding_keeps_graph_but_contributes_no_loss_or_metrics():
    request = ForwardBatch(
        (ForwardItem("a", (datum(),)),),
        "score_centered_mis",
        {"sampling_temperature": 0.7},
    )
    rows = pad_slot_rows(prepare_batch(request, {"a": 0}).slot_rows, 2)
    batch = batch_from_rows(rows)
    logits = torch.randn(1, 3, 4, requires_grad=True)
    loss, out = evaluate(batch, logits)
    loss.backward()
    assert out["per_datum"][1]["loss"] == 0
    assert out["per_datum"][1]["metrics"]["tokens"] == 0
    assert logits.grad[0, -1].abs().sum() == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("sampling_mask_logprobs", None),
        ("sampling_mask_logprobs", tensor([math.log(0.2)] * 3)),
        ("sampling_mask_ids", tensor([0, 2, 2], "int64")),
    ],
)
def test_invalid_distribution_rejected_before_distributed_dispatch(field, value):
    item = datum()
    inputs = dict(item.loss_fn_inputs)
    inputs.pop(field)
    if value is not None:
        inputs[field] = value
    request = ForwardBatch(
        (ForwardItem("a", (Datum(item.model_input, inputs),)),),
        "score_centered_mis",
        {"sampling_temperature": 0.7},
    )
    with pytest.raises(ValueError):
        prepare_batch(request, {"a": 0})


def distributed_check(rank, rendezvous, layout, pre_sliced):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        tp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        cp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        cp_rank, tp_rank = divmod(rank, 2)
        request = ForwardBatch(
            (ForwardItem("a", (datum(), datum(0))),),
            "score_centered_mis",
            {"sampling_temperature": 0.7},
        )
        batch = batch_from_rows(
            prepare_batch(request, {"a": 0}, sequence_alignment=4).slot_rows
        )
        full = torch.tensor(
            [[[0.0, 100.0, 0.0, 0.0]] * 6],
            requires_grad=True,
        )
        reference, ref_out = evaluate(batch, full)
        reference.backward()

        def select(length):
            # Noncontiguous (zigzag) or contiguous CP ownership, including empty
            # support rows. Every response token belongs to exactly one rank.
            return [
                i
                for i in range(length)
                if (i % 2 if layout == "zigzag" else i >= 2) == cp_rank
            ]

        global_indices = [offset + i for offset in (0, 3) for i in select(3)]
        shard = (
            full.detach()[:, global_indices, tp_rank * 2 : tp_rank * 2 + 2]
            .clone()
            .requires_grad_()
        )
        proc = processors(
            cp=SimpleNamespace(size=2, group=cp_groups[tp_rank]),
            tp=SimpleNamespace(size=2, rank=tp_rank, group=tp_groups[cp_rank]),
            indices=select,
        )
        if pre_sliced:
            batch["rollout_log_probs"] = [
                torch.as_tensor(values)[select(len(values))]
                for values in batch["rollout_log_probs"]
            ]
        loss, out = evaluate(batch, shard, proc)
        loss.backward()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(
            shard.grad, full.grad[:, global_indices, tp_rank * 2 : tp_rank * 2 + 2]
        )
        for actual, expected in zip(
            out["per_datum"], ref_out["per_datum"], strict=True
        ):
            torch.testing.assert_close(actual["logprobs"], expected["logprobs"])
            assert actual["metrics"] == pytest.approx(expected["metrics"])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("layout", ["zigzag", "contiguous"])
@pytest.mark.parametrize("pre_sliced", [False, True])
def test_tensor_and_context_parallel_gradients_match_reference(
    tmp_path, layout, pre_sliced
):
    mp.spawn(
        distributed_check,
        args=(f"file://{tmp_path}/rendezvous", layout, pre_sliced),
        nprocs=4,
    )


def _multi_token_datum(length: int, seed: int) -> Datum:
    rng = torch.Generator().manual_seed(seed)
    input_tokens = torch.randint(0, 4, (length,), generator=rng).tolist()
    targets = torch.randint(0, 4, (length,), generator=rng).tolist()
    weights = [1.0 if i % 5 != 4 else 0.0 for i in range(length)]
    advantages = (torch.randn(length, generator=rng) * 1.5).tolist()
    mask_ids, mask_offsets, mask_logprobs, sampled_logprobs = [], [0], [], []
    for i, target in enumerate(targets):
        if weights[i] == 0.0:
            sampled_logprobs.append(0.0)
            mask_offsets.append(len(mask_ids))
            continue
        support = sorted({target, (target + 1) % 4, (target + 3) % 4})
        raw = torch.randn(len(support), generator=rng)
        logq = torch.log_softmax(raw, dim=0)
        mask_ids.extend(support)
        mask_logprobs.extend(logq.tolist())
        mask_offsets.append(len(mask_ids))
        sampled_logprobs.append(float(logq[support.index(target)]))
    return Datum(
        ModelInput.from_ints(input_tokens),
        {
            "target_tokens": tensor(targets, "int64"),
            "weights": tensor(weights),
            "advantages": tensor(advantages),
            "logprobs": tensor(sampled_logprobs),
            "sampling_mask_ids": tensor(mask_ids, "int64"),
            "sampling_mask_offsets": tensor(mask_offsets, "int64"),
            "sampling_mask_logprobs": tensor(mask_logprobs),
        },
    )


def _miles_zigzag_slice(
    values: torch.Tensor,
    total_length: int,
    response_length: int,
    cp_rank: int,
    cp_size: int,
) -> torch.Tensor:
    # Each rank owns one chunk from each end of the sequence.
    chunk_size = math.ceil(total_length / (2 * cp_size))
    logit_rows = torch.arange(total_length - response_length - 1, total_length - 1)
    chunk_ids = logit_rows // chunk_size
    return values[(chunk_ids == cp_rank) | (chunk_ids == 2 * cp_size - 1 - cp_rank)]


def _allgather_cp_processors(
    cp_rank: int, cp_size: int, cp_group: dist.ProcessGroup | None, piece_rows: int
) -> SimpleNamespace:
    cp = SimpleNamespace(size=cp_size, rank=cp_rank, group=cp_group)
    tp = SimpleNamespace(size=1, rank=0, group=None)
    global_start = cp_rank * piece_rows

    def chunks(
        logits: torch.Tensor, **kwargs: Any
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, Sequence[int]]]:
        seq_start = 0
        for tokens, total_length, response_length in zip(
            kwargs["unconcat_tokens"],
            kwargs["total_lengths"],
            kwargs["response_lengths"],
            strict=True,
        ):
            logit_start = seq_start + total_length - response_length - 1
            logit_end = seq_start + total_length - 1
            start = max(logit_start, global_start)
            end = min(logit_end, global_start + piece_rows)
            if end <= start:
                yield logits[0, 0:0], tokens[0:0], ()
            else:
                local_start = start - global_start
                local_end = end - global_start
                yield (
                    logits[0, local_start:local_end],
                    tokens[start + 1 - seq_start : end + 1 - seq_start],
                    range(start - logit_start, end - logit_start),
                )
            seq_start += total_length

    return SimpleNamespace(
        get_parallel_state=lambda: SimpleNamespace(cp=cp, tp=tp),
        _iter_response_chunks=chunks,
    )


def _allgather_cp_distributed_check(
    rank: int, rendezvous: str, pre_sliced: bool
) -> None:
    cp_size = 4
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=cp_size
    )
    try:
        cases = [[1], [7], [511], [137, 255, 119]]
        for case_idx, lengths in enumerate(cases):
            items = tuple(
                _multi_token_datum(length, seed=100 * case_idx + j + 1)
                for j, length in enumerate(lengths)
            )
            for loss_name in ("mis", "score_centered", "score_centered_mis"):
                request = ForwardBatch(
                    (ForwardItem("a", items),),
                    loss_name,
                    {"sampling_temperature": 0.7},
                )
                prepared = prepare_batch(request, {"a": 0})
                ref_batch = batch_from_rows(prepared.slot_rows, loss_name)
                total_tokens = sum(ref_batch["total_lengths"])
                padded_tokens = ((total_tokens + 127) // 128) * 128
                piece_rows = padded_tokens // cp_size
                gen = torch.Generator().manual_seed(1000 + case_idx)
                packed_logits = torch.randn(
                    1, padded_tokens, 4, generator=gen, requires_grad=True
                )

                ref_slices = []
                seq_start = 0
                for total_length, response_length in zip(
                    ref_batch["total_lengths"],
                    ref_batch["response_lengths"],
                    strict=True,
                ):
                    logit_start = seq_start + total_length - response_length - 1
                    logit_end = seq_start + total_length - 1
                    ref_slices.append(packed_logits[:, logit_start:logit_end, :])
                    seq_start += total_length
                ref_logits = torch.cat(ref_slices, dim=1)
                ref_loss, ref_out = evaluate(ref_batch, ref_logits)
                ref_loss.backward()

                cp_batch = batch_from_rows(prepared.slot_rows, loss_name)
                if pre_sliced:
                    cp_batch["rollout_log_probs"] = [
                        _miles_zigzag_slice(
                            torch.as_tensor(values, dtype=torch.float32),
                            total_length,
                            response_length,
                            rank,
                            cp_size,
                        )
                        for values, total_length, response_length in zip(
                            cp_batch["rollout_log_probs"],
                            cp_batch["total_lengths"],
                            cp_batch["response_lengths"],
                            strict=True,
                        )
                    ]

                local_logits = (
                    packed_logits[:, rank * piece_rows : (rank + 1) * piece_rows, :]
                    .detach()
                    .clone()
                    .requires_grad_()
                )
                proc = _allgather_cp_processors(
                    rank, cp_size, dist.group.WORLD, piece_rows
                )
                args = Namespace(
                    vocab_size=4,
                    true_on_policy_mode=False,
                    allgather_cp=True,
                    qkv_format="thd",
                )
                loss, out = loss_function(
                    args, cp_batch, local_logits, None, processors=proc
                )
                loss.backward()

                torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    local_logits.grad,
                    packed_logits.grad[
                        :, rank * piece_rows : (rank + 1) * piece_rows, :
                    ],
                    rtol=1e-5,
                    atol=1e-5,
                )
                for actual, expected in zip(
                    out["per_datum"], ref_out["per_datum"], strict=True
                ):
                    torch.testing.assert_close(
                        actual["loss"], expected["loss"], rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(
                        actual["logprobs"], expected["logprobs"], rtol=1e-5, atol=1e-5
                    )
                    assert actual["metrics"] == pytest.approx(
                        expected["metrics"], rel=1e-5, abs=1e-5
                    )
        if pre_sliced:
            # A full response on just one rank must fail everywhere before gathering shards.
            if rank == 0:
                cp_batch["rollout_log_probs"][0] = ref_batch["rollout_log_probs"][0]
            with pytest.raises(ValueError, match=r"rollout_log_probs\[0\]"):
                loss_function(args, cp_batch, local_logits, None, processors=proc)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("pre_sliced", [True, False], ids=["zigzag", "full"])
def test_allgather_cp_reconstructs_zigzag_rollout_logprobs(
    tmp_path: Path, pre_sliced: bool
) -> None:
    mp.spawn(
        _allgather_cp_distributed_check,
        args=(f"file://{tmp_path}/rendezvous", pre_sliced),
        nprocs=4,
    )


def _malformed_rollout_metadata_check(rank: int, rendezvous: str) -> None:
    cp_size = 2
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=cp_size
    )
    try:
        cp = SimpleNamespace(size=cp_size, rank=rank, group=dist.group.WORLD)
        args = Namespace(qkv_format="thd")
        device = torch.device("cpu")

        # Empty batch on every rank returns cleanly.
        empty = {"response_lengths": [], "total_lengths": [], "rollout_log_probs": []}
        assert _full_rollout_logprobs(args, empty, cp=cp, device=device) == []

        one_row = {
            "response_lengths": [4],
            "total_lengths": [5],
            "rollout_log_probs": [torch.zeros(4)],
        }
        two_rows = {
            "response_lengths": [4, 4],
            "total_lengths": [5, 5],
            "rollout_log_probs": [torch.zeros(4), torch.zeros(4)],
        }
        malformed_batches = [
            # Empty on rank 0 while rank 1 has data.
            (empty if rank == 0 else one_row, "matching rollout_log_probs metadata"),
            # Missing rollout_log_probs entry on rank 0 (would fail strict zip).
            (
                {**two_rows, "rollout_log_probs": [torch.zeros(4)]}
                if rank == 0
                else two_rows,
                "matching rollout_log_probs metadata",
            ),
            # Missing total_lengths entry on rank 0.
            (
                {**two_rows, "total_lengths": [5]} if rank == 0 else two_rows,
                "matching rollout_log_probs metadata",
            ),
            # Different non-empty row counts across ranks.
            (one_row if rank == 0 else two_rows, "matching rollout_log_probs metadata"),
            # Same row count, mismatched response_lengths[0] across ranks.
            (
                {
                    "response_lengths": [6],
                    "total_lengths": [7],
                    "rollout_log_probs": [torch.zeros(6)],
                }
                if rank == 0
                else one_row,
                r"response_lengths\[0\]",
            ),
        ]
        for batch, pattern in malformed_batches:
            with pytest.raises(ValueError, match=pattern):
                _full_rollout_logprobs(args, batch, cp=cp, device=device)
    finally:
        dist.destroy_process_group()


def test_full_rollout_logprobs_rejects_malformed_ranks_collectively(
    tmp_path: Path,
) -> None:
    mp.spawn(
        _malformed_rollout_metadata_check,
        args=(f"file://{tmp_path}/rendezvous",),
        nprocs=2,
    )


def test_hooked_get_batch_preserves_probabilities_through_loss(miles):
    request = ForwardBatch(
        (ForwardItem("a", (datum(),)),),
        "score_centered_mis",
        {"sampling_temperature": 0.7},
    )
    data = batch_from_rows(prepare_batch(request, {"a": 0}).slot_rows)
    keys = [key for key in data if not key.startswith("rollout_sampling_mask_")]
    batch = miles.model.get_batch(SimpleNamespace(rollout_data=data), keys)
    logits = torch.tensor([[[0.0, 100.0, 0.0, 0.0]] * 2], requires_grad=True)
    loss, outputs = evaluate(batch, logits)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert outputs["per_datum"][0]["metrics"]["tokens"] == 1


@pytest.mark.parametrize("unweighted_first", [False, True])
def test_omitted_weights_mask_prompt_and_mix_with_explicit_clients(unweighted_first):
    item = datum()
    inputs = dict(item.loss_fn_inputs)
    inputs.pop("weights")
    inputs["target_tokens"] = tensor([1, 2, 3], "int64")
    inputs["advantages"] = tensor([0.0, 2.0, 0.0])
    inputs["logprobs"] = tensor([0.0, math.log(0.3), 0.0])
    inputs["sampling_mask_offsets"] = tensor([0, 0, 3, 3], "int64")
    implicit = Datum(ModelInput.from_ints([1, 1, 2]), inputs)
    rows = [implicit, datum()] if unweighted_first else [datum(), implicit]
    request = ForwardBatch(
        (ForwardItem("a", tuple(rows)),),
        "score_centered_mis",
        {"sampling_temperature": 0.7},
    )
    prepared = prepare_batch(request, {"a": 0})
    batch = batch_from_rows(prepared.slot_rows)
    index = 0 if unweighted_first else 1
    assert torch.as_tensor(batch["loss_weights"][index]).tolist() == [0.0, 1.0, 0.0]
    assert all("weights" in row for _, row in prepared.slot_rows)


@pytest.mark.parametrize("missing", ["registry", "positions", "parallel"])
def test_unsupported_miles_loss_api_fails_at_install(missing):
    def chunks(logits, *, include_response_indices):
        return iter(())

    losses = SimpleNamespace(TINKER_LOSS_FUNCTIONS={})
    proc = SimpleNamespace(
        _iter_response_chunks=chunks, get_parallel_state=lambda: None
    )
    if missing == "registry":
        del losses.TINKER_LOSS_FUNCTIONS
    elif missing == "positions":
        proc._iter_response_chunks = lambda logits: iter(())
    else:
        del proc.get_parallel_state
    with pytest.raises(RuntimeError, match="Miles exact-support replay requires"):
        install_losses(losses, proc)


def _install_stub_miles_score_centering(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a minimal contract-compatible stub when Miles isn't on sys.path."""
    try:
        importlib.import_module(
            "miles.backends.training_utils.loss.hub.score_centering"
        )
        return
    except ImportError:
        pass

    @dataclass(frozen=True)
    class ScoreCenteringInputs:
        train_log_probs: torch.Tensor
        train_head_log_probs: torch.Tensor
        rollout_log_probs: torch.Tensor
        rollout_head_log_probs: torch.Tensor
        head_mask: torch.Tensor
        advantages: torch.Tensor
        mode: str = "none"
        tis_clip: float = 2.0
        mis_low: float = 0.5
        mis_high: float = 5.0
        eps: float = 1e-6

    def selected_log_probs_and_entropy(
        logits,
        token_ids,
        *,
        group=None,
        vocab_size=None,
        temperature=1.0,
        chunk_size=-1,
        with_entropy=False,
    ):
        if logits.size(0) == 0:
            return logits.sum(-1, keepdim=True).expand_as(token_ids), logits.sum(-1)
        valid_cols = vocab_size if vocab_size is not None else logits.size(-1)
        logp = torch.log_softmax(logits[:, :valid_cols].float() / temperature, dim=-1)
        valid = token_ids >= 0
        gathered = torch.where(valid, logp.gather(-1, token_ids.clamp(min=0)), 0.0)
        entropy = (
            -(logp.exp() * logp).sum(-1)
            if with_entropy
            else logits.new_zeros(logits.size(0))
        )
        return gathered, entropy

    def score_centering_loss(inputs: ScoreCenteringInputs):
        with torch.no_grad():
            p = (
                inputs.train_head_log_probs.detach()
                .exp()
                .masked_fill(~inputs.head_mask, 0.0)
            )
            q = (
                inputs.rollout_head_log_probs.detach()
                .exp()
                .masked_fill(~inputs.head_mask, 0.0)
            )
            p_mass, q_mass = p.sum(-1), q.sum(-1)
            rho = (1.0 - q_mass).clamp_min(inputs.eps) / (1.0 - p_mass).clamp_min(
                inputs.eps
            )
            log_ratio_head = (
                inputs.train_head_log_probs.detach()
                - inputs.rollout_head_log_probs.detach()
            )
            log_ratio = (
                inputs.train_log_probs.detach() - inputs.rollout_log_probs.detach()
            )
            if inputs.mode == "none":
                head_mass = q
                alpha = rho
                weight = torch.ones_like(log_ratio)
            elif inputs.mode == "tis":
                head_mass = torch.minimum(p, inputs.tis_clip * q)
                alpha = (inputs.tis_clip * rho).clamp_max(1.0)
                weight = log_ratio.clamp(max=math.log(inputs.tis_clip)).exp()
            elif inputs.mode == "mis":
                inside_head = (log_ratio_head >= math.log(inputs.mis_low)) & (
                    log_ratio_head <= math.log(inputs.mis_high)
                )
                head_mass = torch.where(inside_head, p, 0.0)
                alpha = (
                    (rho >= 1.0 / inputs.mis_high) & (rho <= 1.0 / inputs.mis_low)
                ).to(p.dtype)
                inside = (log_ratio >= math.log(inputs.mis_low)) & (
                    log_ratio <= math.log(inputs.mis_high)
                )
                weight = torch.where(
                    inside, log_ratio.clamp(max=math.log(inputs.mis_high)).exp(), 0.0
                )
            else:
                raise ValueError(f"Unknown mode: {inputs.mode}")
            residual = head_mass - alpha.unsqueeze(-1) * p
        correction = (
            residual * torch.where(residual != 0, inputs.train_head_log_probs, 0.0)
        ).sum(-1)
        loss = -inputs.advantages.detach() * (
            weight * torch.where(weight != 0, inputs.train_log_probs, 0.0) - correction
        )
        return loss, SimpleNamespace(
            correction=correction.detach(),
            train_head_mass=p_mass,
            rollout_head_mass=q_mass,
            tail_ratio=rho,
            importance_weight=weight,
        )

    mod = pytypes.ModuleType("miles.backends.training_utils.loss.hub.score_centering")
    mod.ScoreCenteringInputs = ScoreCenteringInputs  # type: ignore[attr-defined]
    mod.score_centering_loss = score_centering_loss  # type: ignore[attr-defined]
    mod.selected_log_probs_and_entropy = selected_log_probs_and_entropy  # type: ignore[attr-defined]
    parts = mod.__name__.split(".")
    for idx in range(1, len(parts)):
        pkg_name = ".".join(parts[:idx])
        if pkg_name not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg_name, pytypes.ModuleType(pkg_name))
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def test_miles_head_tail_delegates_with_tail_target_padded_vocab_and_empty_cp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_miles_score_centering(monkeypatch)
    tail_datum = Datum(
        ModelInput.from_ints([1, 2]),
        {
            "target_tokens": tensor([0, 3], "int64"),
            "weights": tensor([0.0, 1.0]),
            "advantages": tensor([0.0, 1.5]),
            "logprobs": tensor([0.0, math.log(0.08)]),
            "sampling_mask_ids": tensor([0, 1], "int64"),
            "sampling_mask_offsets": tensor([0, 0, 2], "int64"),
            "sampling_mask_logprobs": tensor([math.log(0.55), math.log(0.25)]),
        },
    )
    request = ForwardBatch(
        (ForwardItem("a", (tail_datum,)),),
        "score_centered_mis",
        {"sampling_temperature": 0.8, "head_tail": 1.0},
    )
    with pytest.raises(ValueError, match="unsupported mis loss_fn_config"):
        prepare_batch(
            ForwardBatch(request.items, "mis", request.loss_fn_config), {"a": 0}
        )
    prepared = prepare_batch(request, {"a": 0})
    batch = batch_from_rows(pad_slot_rows(prepared.slot_rows, multiple=2))
    batch["loss_fn_config"] = {"sampling_temperature": 0.8, "head_tail": 1.0}
    logits = torch.tensor(
        [
            [
                [1.0, 0.5, -0.5, -1.0, 8.0, 8.0],
                [2.0, 1.0, -0.5, -1.5, 8.0, 8.0],
                [0.0, 0.0, 0.0, 0.0, 8.0, 8.0],
            ]
        ],
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    loss, outputs = evaluate(batch, logits)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[..., 4:]) == 0
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[0, 2]) == 0
    assert outputs["per_datum"][0]["metrics"]["tokens"] == 1
    assert "sampler_trainer_kl" in outputs["per_datum"][0]["metrics"]
    metrics = outputs["per_datum"][0]["metrics"]
    assert "sc_train_head_mass" in metrics
    delta = (logits[0, 1, :4].float() / 0.8).log_softmax(0)[3].item() - math.log(0.08)
    assert metrics["log_ratio_sq"] == pytest.approx(delta**2)
    assert metrics["mis_masked_high_fraction"] == 0
    assert metrics["log_ratio_gt_3"] == 0
    assert "mis_masked_trainer_mass" not in metrics
    assert outputs["per_datum"][1]["metrics"]["tokens"] == 0

    tis_request = ForwardBatch(
        (ForwardItem("a", (tail_datum,)),),
        "score_centered_tis",
        {"sampling_temperature": 0.8, "tis_clip": 2.0, "head_tail": 1.0},
    )
    tis_prepared = prepare_batch(tis_request, {"a": 0})
    tis_batch = batch_from_rows(pad_slot_rows(tis_prepared.slot_rows, multiple=2))
    tis_batch["loss_fn"] = "score_centered_tis"
    tis_batch["loss_fn_config"] = dict(tis_request.loss_fn_config)
    tis_logits = logits.detach().clone().requires_grad_(True)
    tis_loss, tis_outputs = evaluate(tis_batch, tis_logits)
    tis_loss.backward()
    assert torch.isfinite(tis_loss) and torch.isfinite(tis_logits.grad).all()
    assert "tis_clipped_fraction" in tis_outputs["per_datum"][0]["metrics"]

    empty_logits = torch.zeros((1, 0, 6), dtype=torch.bfloat16, requires_grad=True)
    empty_loss, _ = evaluate(batch, empty_logits, proc=processors(indices=lambda _: []))
    empty_loss.backward()
    assert empty_loss == 0 and empty_logits.grad.shape == (1, 0, 6)


def _cp_empty_rank_head_tail_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        # Simulate an older Miles build whose empty-chunk return stays BF16.
        with pytest.MonkeyPatch.context() as monkeypatch:
            _install_stub_miles_score_centering(monkeypatch)
            tail_datum = Datum(
                ModelInput.from_ints([1, 2]),
                {
                    "target_tokens": tensor([0, 3], "int64"),
                    "weights": tensor([0.0, 1.0]),
                    "advantages": tensor([0.0, 1.5]),
                    "logprobs": tensor([0.0, math.log(0.08)]),
                    "sampling_mask_ids": tensor([0, 1], "int64"),
                    "sampling_mask_offsets": tensor([0, 0, 2], "int64"),
                    "sampling_mask_logprobs": tensor([math.log(0.55), math.log(0.25)]),
                },
            )
            request = ForwardBatch(
                (ForwardItem("a", (tail_datum,)),),
                "score_centered",
                {"sampling_temperature": 0.8, "head_tail": 1.0},
            )
            prepared = prepare_batch(request, {"a": 0})
            batch = batch_from_rows(prepared.slot_rows)
            batch["loss_fn_config"] = dict(request.loss_fn_config)
            if rank == 0:
                logits = torch.tensor(
                    [
                        [
                            [1.0, 0.5, -0.5, -1.0, 8.0, 8.0],
                            [2.0, 1.0, -0.5, -1.5, 8.0, 8.0],
                        ]
                    ],
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )

                def indices_fn(length: int) -> list[int]:
                    return list(range(length))
            else:
                logits = torch.zeros(
                    (1, 0, 6), dtype=torch.bfloat16, requires_grad=True
                )

                def indices_fn(_: int) -> list[int]:
                    return []

            cp_proc = SimpleNamespace(
                _iter_response_chunks=lambda out, **kwargs: [
                    (out[0], None, indices_fn(kwargs["response_lengths"][0]))
                ],
                get_parallel_state=lambda: SimpleNamespace(
                    tp=SimpleNamespace(size=1, rank=0, group=None),
                    cp=SimpleNamespace(size=2, rank=rank, group=dist.group.WORLD),
                ),
            )
            loss, outputs = evaluate(batch, logits, proc=cp_proc)
            loss.backward()
            assert torch.isfinite(loss)
            assert outputs["per_datum"][0]["logprobs"].dtype == torch.float32
    finally:
        dist.destroy_process_group()


def test_miles_head_tail_cp_empty_rank_bf16_all_reduce(tmp_path: Path) -> None:
    mp.spawn(
        _cp_empty_rank_head_tail_worker,
        args=((tmp_path / "rdv").as_uri(),),
        nprocs=2,
        join=True,
    )


def test_driver_validation_blocks_gpu_worker_crashes_and_handles_untrained_ignore_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1a: untrained token with recorded head and ignore label (-100) must not crash GPU loss.
    _install_stub_miles_score_centering(monkeypatch)
    batch = {
        "loss_fn": "score_centered",
        "loss_fn_config": {"sampling_temperature": 1.0, "head_tail": 1.0},
        "unconcat_tokens": [torch.tensor([1, 2, 3], dtype=torch.long)],
        "total_lengths": [3],
        "response_lengths": [2],
        "target_tokens": [torch.tensor([-100, 3], dtype=torch.long)],
        "loss_weights": [torch.tensor([0.0, 1.0])],
        "loss_masks": [torch.tensor([1.0, 1.0])],
        "advantages": [torch.tensor([0.0, 1.0])],
        "rollout_log_probs": [torch.tensor([0.0, math.log(0.1)])],
        "rollout_sampling_mask_ids": [torch.tensor([0, 1, 0, 1], dtype=torch.long)],
        "rollout_sampling_mask_offsets": [torch.tensor([0, 2, 4], dtype=torch.long)],
        "rollout_sampling_mask_logprobs": [
            torch.tensor([math.log(0.5), math.log(0.3), math.log(0.5), math.log(0.3)])
        ],
        "sample_indices": [0],
    }
    logits = torch.randn((1, 2, 4), requires_grad=True)
    loss, _ = evaluate(batch, logits)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()

    # 1b & 1d: out-of-vocab target_tokens and sampling_mask_ids are rejected on the driver.
    with pytest.raises(ValueError, match="target_tokens token IDs must be below"):
        validate_row_limits(
            [(0, {"target_len": 1, "tokens": [1], "target_tokens": [4]})],
            vocab_size=4,
            max_tokens=16,
        )
    with pytest.raises(ValueError, match="sampling_mask_ids token IDs must be below"):
        validate_row_limits(
            [
                (
                    0,
                    {
                        "target_len": 1,
                        "tokens": [1],
                        "target_tokens": [2],
                        "sampling_mask_ids": [4],
                    },
                )
            ],
            vocab_size=4,
            max_tokens=16,
        )

    # 1c: head_tail on Miles images lacking miles...score_centering fails fast on driver.
    monkeypatch.delitem(
        sys.modules,
        "miles.backends.training_utils.loss.hub.score_centering",
        raising=False,
    )
    monkeypatch.setattr(
        "spindle.backends.miles_runtime.score_centering._has_miles_score_centering",
        lambda: False,
    )
    with pytest.raises(ValueError, match="head_tail score centering requires a Miles"):
        validate_score_centering_runtime(
            "score_centered",
            {"sampling_temperature": 1.0, "head_tail": 1.0},
            vocab_size=4,
        )
    with pytest.raises(ValueError, match="resolved model vocabulary size"):
        validate_score_centering_runtime(
            "score_centered",
            {"sampling_temperature": 1.0},
            vocab_size=None,
        )


@pytest.mark.parametrize(
    "loss_fn", ["score_centered", "score_centered_tis", "score_centered_mis"]
)
def test_miles_head_tail_zero_expected_gradient_under_modeled_distribution(
    monkeypatch: pytest.MonkeyPatch, loss_fn: str
) -> None:
    """Verify arXiv:2609.20807 Eq. 5/12/14: E_{q_hat}[grad_z L_t] == 0 under constant A."""
    _install_stub_miles_score_centering(monkeypatch)
    base_logits = torch.tensor([1.2, 0.5, -0.3, -0.9], dtype=torch.float32)
    p = torch.softmax(base_logits, dim=-1)
    q_head = torch.tensor([0.50, 0.25], dtype=torch.float32)
    rho = (1.0 - q_head.sum()) / (1.0 - p[:2].sum())
    q_hat = torch.cat((q_head, rho * p[2:]))

    expected_grad = torch.zeros_like(base_logits)
    for tok in range(4):
        logits = base_logits.view(1, 1, 4).clone().detach().requires_grad_(True)
        batch = {
            "loss_fn": loss_fn,
            "loss_fn_config": {"sampling_temperature": 1.0, "head_tail": 1.0},
            "unconcat_tokens": [torch.tensor([0, tok], dtype=torch.long)],
            "total_lengths": [2],
            "response_lengths": [1],
            "target_tokens": [torch.tensor([tok], dtype=torch.long)],
            "loss_weights": [torch.tensor([1.0])],
            "loss_masks": [torch.tensor([1.0])],
            "advantages": [torch.tensor([1.0])],
            "rollout_log_probs": [torch.tensor([math.log(float(q_hat[tok]))])],
            "rollout_sampling_mask_ids": [torch.tensor([0, 1], dtype=torch.long)],
            "rollout_sampling_mask_offsets": [torch.tensor([0, 2], dtype=torch.long)],
            "rollout_sampling_mask_logprobs": [q_head.log()],
            "sample_indices": [0],
        }
        loss, _ = evaluate(batch, logits)
        loss.backward()
        expected_grad += float(q_hat[tok]) * logits.grad[0, 0]
    torch.testing.assert_close(
        expected_grad, torch.zeros_like(expected_grad), atol=1e-5, rtol=0
    )
