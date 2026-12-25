"""Encode safetensors headers without loading torch."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def encode_header(tensors: Mapping[str, Mapping[str, Any]]) -> bytes:
    header = json.dumps(
        {"__metadata__": {"format": "pt"}, **tensors},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    padded = header.ljust(-(-len(header) // 8) * 8)
    return len(padded).to_bytes(8, "little") + padded


def merge_headers(shards: Iterable[Path]) -> tuple[bytes, list[int]]:
    """Return one header for the shards' joined data, and where each shard's data starts."""
    merged: dict[str, Any] = {}
    starts = []
    total = 0
    for path in shards:
        with path.open("rb") as shard:
            length = int.from_bytes(shard.read(8), "little")
            tensors = json.loads(shard.read(length))
        tensors.pop("__metadata__", None)
        for tensor in tensors.values():
            tensor["data_offsets"] = [total + n for n in tensor["data_offsets"]]
        merged |= tensors
        starts.append(8 + length)
        total += path.stat().st_size - starts[-1]
    return encode_header(merged), starts
