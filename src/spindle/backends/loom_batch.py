"""Pack whole Tinker documents and score their explicit, position-aligned targets."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import loom
import numpy as np
import torch
import torch.distributed as dist
from loom.engine import PackedDocuments
from loom.kernels.attention.cp.layout import aligned_document_lengths
from tinker import Datum, ForwardBackwardOutput
from torch import Tensor

from spindle.stability.codec import REPLAY_FIELDS

from .contract import ForwardBatch
from .loom_replay import compute_replay_loss_chunk
from .lora_data import (
    PreparedBatch,
    build_outputs,
    datum_row,
    prepare_rows,
    shaped_values,
)
from .losses import loss_config, policy_terms
from .score_centering import REPLAY_LOSSES, is_head_tail, validate_support


@dataclass
class _Replay:
    mask_ids: Tensor
    mask_offsets: Tensor
    mask_logprobs: Tensor


@dataclass
class _Loss:
    weights: Tensor
    advantages: Tensor | None
    sampling: Tensor | None
    loss: str
    config: dict[str, float]
    replay: _Replay | None

    def __call__(self, chunk: loom.LossChunk) -> tuple[Tensor, dict[str, Tensor]]:
        weights = chunk.gather(self.weights).masked_fill_(~chunk.mask, 0)
        scores = chunk.logprobs
        if self.sampling is None:
            terms = scores
        else:
            assert self.advantages is not None
            sampling = chunk.gather(self.sampling)
            advantages = chunk.gather(self.advantages)
            if self.replay is not None:
                sampled, losses, diagnostics = compute_replay_loss_chunk(
                    chunk.logits,
                    positions=chunk.row_indices + 1,
                    labels=chunk.target_ids,
                    weights=weights,
                    sampling_logprobs=sampling,
                    advantages=advantages,
                    sampling_mask_ids=self.replay.mask_ids,
                    sampling_mask_offsets=self.replay.mask_offsets,
                    sampling_mask_logprobs=self.replay.mask_logprobs,
                    loss_fn=self.loss,
                    loss_config=self.config,
                )
                # Replay uses the sampler temperature and support.
                return losses.sum(), {
                    "sampled": sampled,
                    "losses": losses,
                    **diagnostics,
                }
            # A masked token can have an arbitrarily small behavior probability.
            inactive = weights == 0
            if self.loss != "dro":
                inactive = inactive | (advantages == 0)
            terms = policy_terms(
                scores,
                torch.where(inactive, scores.detach(), sampling),
                advantages,
                self.loss,
                self.config,
            )
        losses = -(terms * weights)
        # Tinker returns every candidate score but only one loss per document.
        per_position = losses.detach().sum(-1) if losses.ndim == 2 else losses
        return losses.sum(), {"losses": per_position}


def prepare(
    batch: ForwardBatch, slots: dict[str, int], vocab_size: int, max_length: int
) -> tuple[PreparedBatch, dict[str, float]]:
    if not batch.items:
        raise ValueError("empty Loom batch")
    is_replay = batch.loss_fn in REPLAY_LOSSES
    config = loss_config(batch.loss_fn, dict(batch.loss_fn_config))

    def convert(datum: Datum, index: int) -> dict[str, Any]:
        if not is_replay and REPLAY_FIELDS.intersection(datum.loss_fn_inputs):
            raise ValueError("replay inputs require a replay loss")
        row = datum_row(datum, batch.loss_fn, index)
        if row["target_len"] > max_length:
            raise ValueError(f"datum {index} exceeds the {max_length} token limit")
        ids, targets = row["tokens"], row["target_tokens"]
        if (ids < 0).any() or (ids >= vocab_size).any():
            raise ValueError(f"datum {index}: input token outside the vocabulary")
        if ((targets < 0) & (targets != loom.IGNORE_INDEX)).any() or (
            targets >= vocab_size
        ).any():
            raise ValueError(f"datum {index}: target outside the vocabulary")
        if "weights" not in row:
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
        row["weights"][targets == loom.IGNORE_INDEX] = 0
        for key in ("weights", "advantages", "sampling_logprobs"):
            if key in row and not np.isfinite(row[key]).all():
                raise ValueError(f"datum {index}: {key} must be finite")
        if is_replay:
            if targets.ndim != 1:
                raise ValueError(
                    f"datum {index}: replay loss {batch.loss_fn!r} requires 1D target_tokens"
                )
            support = validate_support(
                datum.loss_fn_inputs,
                targets,
                row["weights"],
                centered=batch.loss_fn != "mis",
                head_tail=is_head_tail(config),
            )
            if (support["sampling_mask_ids"] >= vocab_size).any():
                raise ValueError(
                    f"datum {index}: sampling support token exceeds model vocabulary"
                )
            row.update(support)
        return row

    return prepare_rows(batch, slots, convert), config


def _packs(prepared: PreparedBatch, cp: int, budget: int) -> Iterator[slice]:
    widths = aligned_document_lengths(prepared.target_lengths, 2 * cp if cp > 1 else 1)
    if max(widths) > budget:
        raise ValueError(f"document with padding exceeds microbatch_tokens={budget}")
    start = used = choices = 0
    for i, ((_, row), width) in enumerate(zip(prepared.slot_rows, widths, strict=True)):
        count = row["target_tokens"].size // row["target_len"]
        if used and (used + width > budget or count != choices):
            yield slice(start, i)
            start, used = i, 0
        used += width
        choices = count
    yield slice(start, len(widths))


def _pack_replay(rows: tuple[dict[str, Any], ...], device: torch.device) -> _Replay:
    lengths = torch.cat([row["sampling_mask_offsets"].diff() for row in rows])
    # Offset zero is empty support for Loom padding (row_indices == -1).
    offsets = torch.cat((lengths.new_zeros(2), lengths)).cumsum(0)
    return _Replay(
        mask_ids=torch.cat([row["sampling_mask_ids"] for row in rows]).to(device),
        mask_offsets=offsets.to(device),
        mask_logprobs=torch.cat([row["sampling_mask_logprobs"] for row in rows]).to(
            device
        ),
    )


def _pack(
    prepared: PreparedBatch,
    selection: slice,
    device: torch.device,
    loss: str,
    config: dict[str, float],
) -> tuple[loom.Microbatch, _Loss]:
    slots, rows = zip(*prepared.slot_rows[selection], strict=True)
    lengths = prepared.target_lengths[selection]

    def field(name: str) -> Tensor:
        values = np.concatenate(
            [row[name].reshape(row["target_len"], -1) for row in rows]
        )
        return torch.from_numpy(values).squeeze(-1).unsqueeze(0).to(device)

    weights = field("weights")
    micro = loom.Microbatch(
        field("tokens"),
        packed=PackedDocuments.from_lengths(lengths, device),
        adapter_slots=torch.tensor(slots),
        target_ids=field("target_tokens"),
        loss_mask=weights.ne(0),
    )
    rl = loss != "cross_entropy"
    return micro, _Loss(
        weights,
        field("advantages") if rl else None,
        field("sampling_logprobs") if rl else None,
        loss,
        config,
        _pack_replay(rows, device) if loss in REPLAY_LOSSES else None,
    )


def _execute_local(
    trainer: loom.Trainer,
    batch: ForwardBatch,
    prepared: PreparedBatch,
    config: dict[str, float],
) -> list[dict[str, Any]]:
    microbatch_tokens = trainer.config.microbatch_tokens
    assert microbatch_tokens
    run = trainer.forward if batch.forward_only else trainer.forward_backward
    cp = trainer.config.parallelism.cp
    device = next(trainer.model.parameters()).device
    outputs: list[dict[str, Any]] = []
    for selection in _packs(prepared, cp, microbatch_tokens):
        micro, loss = _pack(prepared, selection, device, batch.loss_fn, config)
        result = run(micro, chunk_loss_fn=loss)
        metrics = {k: v[0].cpu() for k, v in result.metrics.items()}
        losses = metrics.pop("losses")
        scores = metrics.pop("sampled") if loss.replay else result.logprobs[0].cpu()
        trained = loss.weights[0].ne(0).cpu() if loss.replay else None
        del result, micro, loss
        start = 0
        for n in prepared.target_lengths[selection]:
            span = slice(start, start + n)
            record: dict[str, Any] = {
                "logprobs": scores[span].numpy(),
                "loss": float(losses[span].sum()),
            }
            if trained is not None:
                active = trained[span]
                summary = {"tokens": float(active.sum())}
                for key, values in metrics.items():
                    summary[key] = float(values[span][active].sum())
                record["metrics"] = summary
            outputs.append(record)
            start += n
    return outputs


def _replica_indices(lengths: tuple[int, ...], replicas: int) -> list[list[int]]:
    """Balance whole documents by token count, keeping each replica in adapter order."""
    loads = [0] * replicas
    indices: list[list[int]] = [[] for _ in loads]
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        rank = min(range(replicas), key=loads.__getitem__)
        indices[rank].append(i)
        loads[rank] += lengths[i]
    for shard in indices:
        shard.sort()
    return indices


def execute(
    trainer: loom.Trainer,
    batch: ForwardBatch,
    prepared: PreparedBatch,
    config: dict[str, float],
    replica_group: dist.ProcessGroup | None = None,
) -> tuple[ForwardBackwardOutput, ...]:
    if replica_group is None:
        return build_outputs(
            batch, prepared, _execute_local(trainer, batch, prepared, config)
        )

    shards = _replica_indices(prepared.target_lengths, replica_group.size())
    indices = shards[replica_group.rank()]
    local = PreparedBatch(
        tuple(prepared.slot_rows[i] for i in indices),
        tuple(prepared.locations[i] for i in indices),
        tuple(prepared.target_lengths[i] for i in indices),
    )
    # A failed or idle replica must still join the result collective.
    error = None
    rows: list[dict[str, Any]] = []
    try:
        if indices:
            rows = _execute_local(trainer, batch, local, config)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    results: list[Any] = [None] * len(shards)
    dist.all_gather_object(results, (error, rows), group=replica_group)
    outputs: list[dict[str, Any]] = [{} for _ in prepared.locations]
    for rank, (failure, records) in enumerate(results):
        if failure is not None:
            raise RuntimeError(f"Loom replica {rank} failed: {failure}")
        for index, record in zip(shards[rank], records, strict=True):
            outputs[index] = record
    return build_outputs(batch, prepared, outputs)
