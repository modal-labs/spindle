from __future__ import annotations

from typing import Any

import numpy as np
from tinker import Datum

from spindle.backends.contract import ForwardBatch
from spindle.backends.lora_data import (
    PreparedBatch,
    build_outputs as build_outputs,
    datum_row,
    prepare_rows,
)
from spindle.backends.score_centering import (
    REPLAY_LOSSES,
    is_head_tail,
    validate_loss_config,
    validate_support,
)
from .replay_data import replay_row

SUPPORTED_LOSSES = (
    frozenset({"cross_entropy", "importance_sampling", "ppo", "cispo", "dro"})
    | REPLAY_LOSSES
)


def pad_slot_rows(
    slot_rows: tuple[tuple[int, dict[str, Any]], ...],
    multiple: int,
) -> tuple[tuple[int, dict[str, Any]], ...]:
    """Pad to a multiple of multiple with zero-weight rows for Miles DP sharding."""
    if multiple <= 1 or len(slot_rows) % multiple == 0:
        return slot_rows
    slot, last = slot_rows[-1]
    pad: dict[str, Any] = {
        "tokens": last["tokens"][:2],
        "target_len": 1,
        "target_tokens": last["tokens"][1:2],
        "padding": True,
    }
    for key in ("weights", "advantages", "sampling_logprobs"):
        if key in last:
            pad[key] = np.zeros(1, dtype=np.float32)
    if "routed_experts" in last:
        route = last["routed_experts"]
        width = route["shape"][1] * route["shape"][2]
        pad["routed_experts"] = {
            "values": route["values"][:width],
            "shape": [1, *route["shape"][1:]],
        }
    if "sampling_mask_ids" in last:
        pad["sampling_mask_ids"] = []
        pad["sampling_mask_offsets"] = [0, 0]
    if "sampling_mask_logprobs" in last:
        pad["sampling_mask_logprobs"] = []
    n_pad = -len(slot_rows) % multiple
    return (*slot_rows, *((slot, dict(pad)) for _ in range(n_pad)))


def prepare_batch(
    batch: ForwardBatch,
    slots: dict[str, int],
    sequence_alignment: int = 1,
) -> PreparedBatch:
    if batch.loss_fn not in SUPPORTED_LOSSES:
        raise ValueError(f"Miles does not support loss {batch.loss_fn!r}")
    if batch.loss_fn in REPLAY_LOSSES:
        validate_loss_config(batch.loss_fn, dict(batch.loss_fn_config))
    if sequence_alignment < 1:
        raise ValueError("sequence_alignment must be at least 1")
    head_tail = (
        is_head_tail(batch.loss_fn_config) if batch.loss_fn in REPLAY_LOSSES else False
    )

    def convert(datum: Datum, index: int) -> dict[str, Any]:
        row = _datum_row(datum, batch.loss_fn, index, head_tail=head_tail)
        _align_row(row, sequence_alignment)
        return row

    return prepare_rows(batch, slots, convert)


def _align_row(row: dict[str, Any], multiple: int) -> None:
    """Pad each sequence to a multiple of ``2 * cp * tp`` so context-parallel
    chunking and tensor-parallel sharding both divide it evenly."""

    pad = -len(row["tokens"]) % multiple
    if pad == 0:
        return
    row.setdefault("unpadded_target_len", int(row["target_len"]))
    filler = row["tokens"][-1]
    row["tokens"] = np.concatenate([row["tokens"], np.full(pad, filler)])
    targets = row["target_tokens"]
    row["target_tokens"] = np.concatenate(
        [targets, np.full((pad, *targets.shape[1:]), filler, dtype=targets.dtype)]
    )
    row["target_len"] = len(row["target_tokens"])
    for key in ("weights", "advantages", "sampling_logprobs"):
        values = row.get(key)
        if values is not None:
            row[key] = np.concatenate(
                [values, np.zeros((pad, *values.shape[1:]), dtype=values.dtype)]
            )
    if "routed_experts" in row:
        route = row["routed_experts"]
        width = route["shape"][1] * route["shape"][2]
        route["values"] = np.concatenate(
            [route["values"], np.full(pad * width, -1, dtype=route["values"].dtype)]
        )
        route["shape"][0] += pad
    if "sampling_mask_offsets" in row:
        offsets = row["sampling_mask_offsets"]
        row["sampling_mask_offsets"] = np.concatenate(
            [offsets, np.full(pad, offsets[-1], dtype=np.int64)]
        )


def _datum_row(
    datum: Datum,
    loss_fn: str,
    datum_index: int,
    *,
    head_tail: bool = False,
) -> dict[str, Any]:
    row = datum_row(datum, loss_fn, datum_index)
    inputs = datum.loss_fn_inputs
    targets = row["target_tokens"]
    shape = targets.shape
    # The final token is a placeholder after the last input position. Labels
    # are gathered separately and must never replace the actual model inputs.
    final_target = targets[-1, 0] if len(shape) == 2 else targets[-1]
    row["tokens"] = np.append(row["tokens"], final_target)
    if loss_fn in REPLAY_LOSSES:
        if len(shape) != 1:
            raise ValueError(
                f"datum {datum_index}: {loss_fn} requires one target per position"
            )
        if "weights" not in row:
            row["weights"] = (
                (row["sampling_logprobs"] != 0) | (row["advantages"] != 0)
            ).astype(np.float32)
        validate_support(
            inputs,
            targets,
            row["weights"],
            centered=loss_fn != "mis",
            head_tail=head_tail,
        )
    row.update(replay_row(inputs, targets, allow_partial_support=head_tail))
    return row
