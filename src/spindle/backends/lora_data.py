"""Decode Tinker labels once and restore per-request results after slot packing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
from tinker import Datum, ForwardBackwardOutput, TensorData

from .contract import ForwardBatch
from .score_centering import REPLAY_LOSSES


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    slot_rows: tuple[tuple[int, dict[str, Any]], ...]
    locations: tuple[tuple[int, int], ...]
    target_lengths: tuple[int, ...]


def prepare_rows(
    batch: ForwardBatch,
    slots: dict[str, int],
    convert: Callable[[Datum, int], dict[str, Any]],
) -> PreparedBatch:
    entries: list[tuple[int, int, int, dict[str, Any], int]] = []
    for item_index, item in enumerate(batch.items):
        if item.model_id not in slots:
            raise ValueError(f"model {item.model_id} is not loaded")
        if not item.data:
            raise ValueError(f"forward_backward has no data for model {item.model_id}")
        for datum_index, datum in enumerate(item.data):
            row = convert(datum, datum_index)
            target_length = int(row.get("unpadded_target_len", row["target_len"]))
            entries.append(
                (slots[item.model_id], item_index, datum_index, row, target_length)
            )

    entries.sort(key=lambda entry: entry[0])
    return PreparedBatch(
        slot_rows=tuple((slot, row) for slot, _, _, row, _ in entries),
        locations=tuple(
            (item_index, datum_index) for _, item_index, datum_index, _, _ in entries
        ),
        target_lengths=tuple(length for *_, length in entries),
    )


def build_outputs(
    batch: ForwardBatch,
    prepared: PreparedBatch,
    raw_outputs: list[dict[str, Any]],
) -> tuple[ForwardBackwardOutput, ...]:
    if len(raw_outputs) != len(prepared.locations):
        raise RuntimeError(
            f"Backend returned {len(raw_outputs)} datum outputs for "
            f"{len(prepared.locations)} inputs"
        )
    grouped: list[list[dict[str, Any] | None]] = [
        [None] * len(item.data) for item in batch.items
    ]
    for location, output, target_length in zip(
        prepared.locations, raw_outputs, prepared.target_lengths, strict=True
    ):
        item_index, datum_index = location
        shape = list(
            batch.items[item_index]
            .data[datum_index]
            .loss_fn_inputs["target_tokens"]
            .shape
            or [target_length]
        )
        values = np.asarray(output["logprobs"], dtype=np.float32)[:target_length]
        grouped[item_index][datum_index] = {
            "loss": float(output["loss"]),
            "logprobs": values.reshape(-1),
            "shape": shape,
            "diagnostics": output.get("metrics"),
        }

    results = []
    for records in grouped:
        if any(record is None for record in records):
            raise RuntimeError("Backend omitted one or more datum outputs")
        complete = [record for record in records if record is not None]
        loss = sum(record["loss"] for record in complete)
        tokens = sum(record["shape"][0] for record in complete)
        results.append(
            ForwardBackwardOutput(
                loss_fn_output_type="ArrayRecord",
                loss_fn_outputs=[
                    {
                        "loss:sum": TensorData(
                            data=[record["loss"]],
                            dtype="float32",
                            shape=[1],
                        ),
                        "logprobs": TensorData(
                            data=record["logprobs"],
                            dtype="float32",
                            shape=record["shape"],
                        ),
                    }
                    for record in complete
                ],
                metrics=_metrics(complete, loss, tokens),
            )
        )
    return tuple(results)


def _metrics(
    complete: list[dict[str, Any]], loss: float, tokens: int
) -> dict[str, float]:
    metrics = {
        "loss:sum": loss,
        "loss:mean": loss / max(tokens, 1),
        "tokens:sum": float(tokens),
        "n_sequences:sum": float(len(complete)),
        "response_length:mean": tokens / max(len(complete), 1),
    }
    diagnostics = [record["diagnostics"] for record in complete]
    if diagnostics and all(row is not None for row in diagnostics):
        trained = sum(row["tokens"] for row in diagnostics)
        metrics["tokens:sum"] = float(trained)
        for key in diagnostics[0].keys() - {"tokens"}:
            total = sum(row[key] for row in diagnostics)
            metrics[f"{key}:sum"] = total
            metrics[f"{key}:mean"] = total / max(trained, 1)
    return metrics


def datum_row(
    datum: Datum,
    loss_fn: str,
    datum_index: int,
) -> dict[str, Any]:
    inputs = datum.loss_fn_inputs
    input_tokens = np.asarray(datum.model_input.to_ints(), dtype=np.int64)
    if not input_tokens.size:
        raise ValueError(f"datum {datum_index}: model_input cannot be empty")
    target = inputs.get("target_tokens")
    if target is None:
        raise ValueError(f"datum {datum_index}: target_tokens is required")
    shape = list(target.shape or [len(target.data)])
    if len(shape) not in (1, 2) or any(size < 1 for size in shape):
        raise ValueError(
            f"datum {datum_index}: target_tokens must have shape [sequence] or [sequence, choices]"
        )
    if shape[0] != len(input_tokens):
        raise ValueError(
            f"datum {datum_index}: target_tokens length {shape[0]} "
            f"does not match model_input length {len(input_tokens)}"
        )
    targets = shaped_values(target, shape, np.int64, datum_index, "target_tokens")
    row: dict[str, Any] = {
        "tokens": input_tokens,
        "target_len": shape[0],
        "target_tokens": targets,
    }
    if loss_fn == "cross_entropy":
        fields = (("weights", "weights"),)
    elif loss_fn in REPLAY_LOSSES:
        fields = (
            ("weights", "weights"),
            ("advantages", "advantages"),
            ("logprobs", "sampling_logprobs"),
        )
    else:
        fields = (("advantages", "advantages"), ("logprobs", "sampling_logprobs"))
    for source, destination in fields:
        value = inputs.get(source)
        if value is not None:
            row[destination] = shaped_values(
                value, shape, np.float32, datum_index, source
            )

    if loss_fn == "cross_entropy":
        row.setdefault("weights", np.ones(shape, dtype=np.float32))
    else:
        missing = [
            name for name in ("advantages", "sampling_logprobs") if name not in row
        ]
        if missing:
            raise ValueError(
                f"datum {datum_index}: {', '.join(missing)} required for {loss_fn}"
            )
    return row


def shaped_values(
    tensor: TensorData,
    shape: list[int],
    dtype: type[np.generic],
    datum_index: int,
    name: str,
) -> np.ndarray:
    values = _tensor_values(tensor)
    actual_shape = list(tensor.shape or [values.size])
    if actual_shape != shape or values.size != prod(shape):
        raise ValueError(
            f"datum {datum_index}: {name} must have shape {shape} with matching data"
        )
    return values.astype(dtype).reshape(shape)


def _tensor_values(tensor: TensorData) -> np.ndarray:
    """Return row-major values; the SDK sends mostly-zero 2-D tensors as CSR."""
    crow = tensor.sparse_crow_indices
    if crow is None:
        return np.asarray(tensor.to_numpy()).reshape(-1)
    values = np.asarray(tensor.data)
    shape = list(tensor.shape or [])
    columns = tensor.sparse_col_indices
    rows, width = (1, shape[0]) if len(shape) == 1 else (shape + [None, None])[:2]
    crow = np.asarray(crow, dtype=np.int64)
    if (
        len(shape) not in (1, 2)
        or columns is None
        or len(crow) != rows + 1
        or crow[0] != 0
        or crow[-1] != len(values)
        or len(columns) != len(values)
        or (np.diff(crow) < 0).any()
    ):
        raise ValueError(
            "CSR TensorData must have shape [sequence] or [sequence, choices] "
            "with row pointers covering its values"
        )
    columns = np.asarray(columns, dtype=np.int64)
    if ((columns < 0) | (columns >= width)).any():
        raise ValueError("CSR TensorData column indices must be within the row width")
    dense = np.zeros(rows * width, dtype=values.dtype)
    row_ids = np.repeat(np.arange(rows), np.diff(crow))
    np.add.at(dense, row_ids * width + columns, values)
    return dense
