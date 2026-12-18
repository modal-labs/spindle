"""Pack whole Tinker documents and score their explicit, position-aligned targets."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import loom
import numpy as np
import torch
import torch.distributed as dist
from loom.engine import PackedDocuments, prepare_microbatch
from loom.kernels.attention.cp.layout import (
    aligned_document_lengths,
    document_zigzag_spans,
)
from loom.layers.adapter_routing import AdapterRouting
from tinker import Datum, ForwardBackwardOutput
from torch import Tensor, nn

from spindle.stability.codec import REPLAY_FIELDS

from .contract import ForwardBatch
from .lora_data import (
    PreparedBatch,
    build_outputs,
    datum_row,
    prepare_rows,
    shaped_values,
)
from .losses import loss_config, policy_terms
from .score_centering import REPLAY_LOSSES


@dataclass
class Pack:
    inputs: dict[str, Any]
    targets: Tensor
    weights: Tensor
    advantages: Tensor | None
    sampling: Tensor | None
    loss: str
    config: dict[str, float]
    head_chunk_size: int


def score(model: nn.Module, batch: Pack) -> Tensor:
    inputs = batch.inputs
    return model(
        inputs["input_ids"],
        packed=inputs["packed"],
        context_parallel=inputs["context_parallel"],
        adapter_slots=inputs["adapter_slots"],
        target_ids=batch.targets,
        head_chunk_size=batch.head_chunk_size,
    )


def objective(scores: Tensor, batch: Pack) -> tuple[Tensor, dict[str, Tensor]]:
    if batch.sampling is None:
        terms = scores
    else:
        assert batch.advantages is not None
        # A masked token can have an arbitrarily small behavior probability.
        inactive = batch.weights == 0
        if batch.loss != "dro":
            inactive = inactive | (batch.advantages == 0)
        terms = policy_terms(
            scores,
            torch.where(inactive, scores.detach(), batch.sampling),
            batch.advantages,
            batch.loss,
            batch.config,
        )
    losses = -(terms * batch.weights)
    return losses.sum(), {"rows": torch.stack((scores.detach(), losses.detach()))}


def prepare(
    batch: ForwardBatch, slots: dict[str, int], vocab_size: int, max_length: int
) -> tuple[PreparedBatch, dict[str, float]]:
    if not batch.items:
        raise ValueError("empty Loom batch")
    if batch.loss_fn in REPLAY_LOSSES:
        raise ValueError(f"Loom does not support replay loss {batch.loss_fn!r}")
    config = loss_config(batch.loss_fn, dict(batch.loss_fn_config))

    def convert(datum: Datum, index: int) -> dict[str, Any]:
        if REPLAY_FIELDS.intersection(datum.loss_fn_inputs):
            raise ValueError("Loom does not support sampler replay")
        row = datum_row(datum, batch.loss_fn, index)
        if row["target_len"] > max_length:
            raise ValueError(f"datum {index} exceeds the {max_length} token limit")
        ids, targets = row["tokens"], row["target_tokens"]
        if (ids < 0).any() or (ids >= vocab_size).any():
            raise ValueError(f"datum {index}: input token outside the vocabulary")
        if ((targets < 0) & (targets != -100)).any() or (targets >= vocab_size).any():
            raise ValueError(f"datum {index}: target outside the vocabulary")
        if batch.loss_fn != "cross_entropy":
            weights = datum.loss_fn_inputs.get("weights")
            row["weights"] = (
                shaped_values(
                    weights, list(targets.shape), np.float32, index, "weights"
                )
                if weights is not None
                else (
                    (row["sampling_logprobs"] != 0) | (row["advantages"] != 0)
                ).astype(np.float32)
            )
        row["weights"][targets == -100] = 0
        for key in ("weights", "advantages", "sampling_logprobs"):
            if key in row and not np.isfinite(row[key]).all():
                raise ValueError(f"datum {index}: {key} must be finite")
        return row

    return prepare_rows(batch, slots, convert), config


def _packs(
    prepared: PreparedBatch, cp: int, budget: int
) -> Iterator[tuple[slice, tuple[int, ...]]]:
    widths = aligned_document_lengths(
        [max(2, n) for n in prepared.target_lengths], 2 * cp if cp > 1 else 1
    )
    if max(widths) > budget:
        raise ValueError(f"document with padding exceeds microbatch_tokens={budget}")
    start = used = choices = 0
    for i, ((_, row), width) in enumerate(zip(prepared.slot_rows, widths, strict=True)):
        count = row["target_tokens"].size // row["target_len"]
        if used and (used + width > budget or count != choices):
            yield slice(start, i), widths[start:i]
            start, used = i, 0
        used += width
        choices = count
    yield slice(start, len(widths)), widths[start:]


def _columns(widths: tuple[int, ...], cp: int, rank: int) -> Tensor:
    spans = document_zigzag_spans(widths, cp, rank)
    return torch.cat([torch.arange(lo, hi) for lo, hi in spans])


def _pack(
    prepared: PreparedBatch,
    selection: slice,
    widths: tuple[int, ...],
    group: dist.ProcessGroup | None,
    device: torch.device,
    loss: str,
    config: dict[str, float],
    head_chunk_size: int,
) -> Pack:
    slots, rows = zip(*prepared.slot_rows[selection], strict=True)
    lengths = prepared.target_lengths[selection]
    cp = group.size() if group is not None else 1
    columns = _columns(widths, cp, group.rank()) if group is not None else slice(None)

    def field(name: str, fill: int = 0) -> Tensor:
        values = np.concatenate(
            [
                np.pad(
                    row[name].reshape(n, -1),
                    ((0, width - n), (0, 0)),
                    constant_values=fill,
                )
                for row, n, width in zip(rows, lengths, widths, strict=True)
            ]
        )
        return torch.from_numpy(values)

    packed = PackedDocuments.from_lengths(widths, device, real_lengths=lengths)
    micro = loom.Microbatch(field("tokens").reshape(1, -1).to(device), packed=packed)
    inputs = prepare_microbatch(micro, group)
    local_widths = tuple(w // cp for w in widths)
    slot_ids = torch.tensor(slots).repeat_interleave(torch.tensor(local_widths))
    inputs["adapter_slots"] = AdapterRouting.from_documents(
        slot_ids.to(device), local_widths, slots
    )

    def local(name: str, fill: int = 0) -> Tensor:
        return field(name, fill)[columns].unsqueeze(0).to(device)

    rl = loss != "cross_entropy"
    return Pack(
        inputs,
        local("target_tokens", -100),
        local("weights"),
        local("advantages") if rl else None,
        local("sampling_logprobs") if rl else None,
        loss,
        config,
        head_chunk_size,
    )


def _collect(
    values: Tensor, widths: tuple[int, ...], group: dist.ProcessGroup | None
) -> Tensor:
    if group is None:
        return values[:, 0].cpu()
    cp = group.size()
    parts = [torch.empty_like(values) for _ in range(cp)]
    dist.all_gather(parts, values.contiguous(), group=group)
    result = torch.empty((2, sum(widths), values.size(-1)), dtype=values.dtype)
    for rank, part in enumerate(parts):
        result[:, _columns(widths, cp, rank)] = part[:, 0].cpu()
    return result


def execute(
    trainer: loom.Trainer[Pack],
    batch: ForwardBatch,
    prepared: PreparedBatch,
    config: dict[str, float],
) -> tuple[ForwardBackwardOutput, ...]:
    microbatch_tokens = trainer.config.microbatch_tokens
    head_chunk_size = trainer.config.head_chunk_size
    assert microbatch_tokens and head_chunk_size
    group = trainer.context_group
    cp = trainer.config.parallelism.cp
    device = next(trainer.model.parameters()).device
    outputs = []
    for selection, widths in _packs(prepared, cp, microbatch_tokens):
        pack = _pack(
            prepared,
            selection,
            widths,
            group,
            device,
            batch.loss_fn,
            config,
            head_chunk_size,
        )
        if batch.forward_only:
            _, metrics = objective(trainer.forward(pack), pack)
        else:
            metrics = trainer.forward_backward(pack, objective)
        scores, losses = _collect(metrics["rows"], widths, group)
        start = 0
        for n, width in zip(prepared.target_lengths[selection], widths, strict=True):
            outputs.append(
                {
                    "logprobs": scores[start : start + n].numpy(),
                    "loss": float(losses[start : start + n].sum()),
                }
            )
            start += width
    return build_outputs(batch, prepared, outputs)
