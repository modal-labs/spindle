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
from .loom_replay import replay_diagnostic_keys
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
class ReplayPack:
    positions: Tensor
    mask_ids: Tensor
    mask_offsets: Tensor
    mask_logprobs: Tensor
    diag_keys: tuple[str, ...]
    sampled: Tensor | None = None
    diags: tuple[Tensor, ...] = ()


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
    forward_only: bool = False
    replay: ReplayPack | None = None


def score(model: nn.Module, batch: Pack) -> Tensor:
    inputs = batch.inputs
    if batch.replay is not None:
        replay = batch.replay
        assert batch.advantages is not None and batch.sampling is not None
        forward_replay = getattr(model, "_spindle_forward_replay", None)
        if forward_replay is None:
            raise RuntimeError(
                "Loom replay losses require bind_replay_forward() on the model"
            )
        token_losses, sampled, *diags = forward_replay(
            inputs["input_ids"],
            local_positions=replay.positions,
            local_targets=batch.targets,
            local_weights=batch.weights,
            local_old_lp=batch.sampling,
            local_adv=batch.advantages,
            adapter_slots=inputs["adapter_slots"],
            packed=inputs["packed"],
            context_parallel=inputs["context_parallel"],
            sampling_mask_ids=replay.mask_ids,
            sampling_mask_offsets=replay.mask_offsets,
            sampling_mask_logprobs=replay.mask_logprobs,
            loss_fn=batch.loss,
            loss_config=batch.config,
            head_chunk_size=batch.head_chunk_size,
            backward=not batch.forward_only,
        )
        replay.sampled = sampled
        replay.diags = tuple(diags)
        return token_losses
    return model(
        inputs["input_ids"],
        packed=inputs["packed"],
        context_parallel=inputs["context_parallel"],
        adapter_slots=inputs["adapter_slots"],
        target_ids=batch.targets,
        head_chunk_size=batch.head_chunk_size,
    )


def objective(scores: Tensor, batch: Pack) -> tuple[Tensor, dict[str, Tensor]]:
    if batch.replay is not None:
        replay = batch.replay
        assert replay.sampled is not None
        rows = torch.stack(
            (replay.sampled.reshape(1, -1, 1), scores.detach().reshape(1, -1, 1))
        )
        active = (batch.weights.reshape(-1) != 0) & (batch.targets.reshape(-1) != -100)
        diag_stack = torch.stack(
            (active.to(dtype=torch.float32), *(d.reshape(-1) for d in replay.diags))
        ).unsqueeze(1)
        return scores.sum(), {"rows": rows, "diags": diag_stack}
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


def _pack_replay(
    rows: tuple[dict[str, Any], ...],
    lengths: tuple[int, ...],
    widths: tuple[int, ...],
    columns: Tensor | slice,
    device: torch.device,
    loss: str,
    config: dict[str, float],
) -> ReplayPack:
    id_parts: list[Tensor] = []
    lp_parts: list[Tensor] = []
    offset_parts: list[Tensor] = [torch.zeros(1, dtype=torch.long)]
    total_ids = 0
    for row, n, width in zip(rows, lengths, widths, strict=True):
        doc_ids: Tensor = row["sampling_mask_ids"]
        doc_offsets: Tensor = row["sampling_mask_offsets"]
        doc_logprobs: Tensor = row["sampling_mask_logprobs"]
        id_parts.append(doc_ids)
        lp_parts.append(doc_logprobs)
        shifted = doc_offsets[1:] + total_ids
        total_ids += int(doc_ids.numel())
        offset_parts.append(shifted)
        if width > n:
            offset_parts.append(torch.full((width - n,), total_ids, dtype=torch.long))

    positions = (
        columns.to(device=device, dtype=torch.long)
        if isinstance(columns, Tensor)
        else torch.arange(sum(widths), device=device, dtype=torch.long)
    )
    mask_ids = (
        torch.cat(id_parts).to(device=device, dtype=torch.long)
        if id_parts
        else torch.empty((0,), device=device, dtype=torch.long)
    )
    mask_logprobs = (
        torch.cat(lp_parts).to(device=device, dtype=torch.float32)
        if lp_parts
        else torch.empty((0,), device=device, dtype=torch.float32)
    )
    mask_offsets = torch.cat(offset_parts).to(device=device, dtype=torch.long)
    return ReplayPack(
        positions=positions,
        mask_ids=mask_ids,
        mask_offsets=mask_offsets,
        mask_logprobs=mask_logprobs,
        diag_keys=replay_diagnostic_keys(loss, config),
    )


def _pack(
    prepared: PreparedBatch,
    selection: slice,
    widths: tuple[int, ...],
    group: dist.ProcessGroup | None,
    device: torch.device,
    loss: str,
    config: dict[str, float],
    head_chunk_size: int,
    *,
    forward_only: bool = False,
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
    replay = (
        _pack_replay(rows, lengths, widths, columns, device, loss, config)
        if loss in REPLAY_LOSSES
        else None
    )
    return Pack(
        inputs,
        local("target_tokens", -100),
        local("weights"),
        local("advantages") if rl else None,
        local("sampling_logprobs") if rl else None,
        loss,
        config,
        head_chunk_size,
        forward_only=forward_only,
        replay=replay,
    )


def _collect(
    values: Tensor, widths: tuple[int, ...], group: dist.ProcessGroup | None
) -> Tensor:
    if group is None:
        return values[:, 0].cpu()
    cp = group.size()
    parts = [torch.empty_like(values) for _ in range(cp)]
    dist.all_gather(parts, values.contiguous(), group=group)
    tail = values.shape[3:]
    result = torch.empty((values.size(0), sum(widths), *tail), dtype=values.dtype)
    for rank, part in enumerate(parts):
        result[:, _columns(widths, cp, rank)] = part[:, 0].cpu()
    return result


def _execute_local(
    trainer: loom.Trainer[Pack],
    batch: ForwardBatch,
    prepared: PreparedBatch,
    config: dict[str, float],
) -> list[dict[str, Any]]:
    microbatch_tokens = trainer.config.microbatch_tokens
    head_chunk_size = trainer.config.head_chunk_size
    assert microbatch_tokens and head_chunk_size
    group = trainer.context_group
    cp = trainer.config.parallelism.cp
    device = next(trainer.model.parameters()).device
    outputs: list[dict[str, Any]] = []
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
            forward_only=batch.forward_only,
        )
        if batch.forward_only:
            _, metrics = objective(trainer.forward(pack), pack)
        else:
            metrics = trainer.forward_backward(pack, objective)
        scores, losses = _collect(metrics["rows"], widths, group)
        diag_tensor = (
            _collect(metrics["diags"], widths, group) if "diags" in metrics else None
        )
        diag_keys = pack.replay.diag_keys if pack.replay is not None else ()
        start = 0
        for n, width in zip(prepared.target_lengths[selection], widths, strict=True):
            record: dict[str, Any] = {
                "logprobs": scores[start : start + n].numpy(),
                "loss": float(losses[start : start + n].sum()),
            }
            if diag_tensor is not None:
                active = diag_tensor[0, start : start + n] > 0.5
                summary: dict[str, float] = {
                    "tokens": float(active.float().sum().item())
                }
                for idx, key in enumerate(diag_keys, start=1):
                    summary[key] = float(
                        diag_tensor[idx, start : start + n][active].sum().item()
                    )
                record["metrics"] = summary
            outputs.append(record)
            start += width
    return outputs


def _replica_indices(lengths: tuple[int, ...], replicas: int) -> list[list[int]]:
    """Balance whole documents by token count, keeping each replica in adapter order."""
    loads = [0] * replicas
    indices: list[list[int]] = [[] for _ in loads]
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        rank = min(range(replicas), key=loads.__getitem__)
        indices[rank].append(i)
        loads[rank] += max(2, lengths[i])
    for shard in indices:
        shard.sort()
    return indices


def execute(
    trainer: loom.Trainer[Pack],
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
