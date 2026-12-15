"""Hugging Face checkpoint layout for fused expert weights."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

import torch

_EXPERT = re.compile(
    r"^(?P<prefix>.+\.mlp\.experts)\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)


def restack_experts(
    weights: Iterable[tuple[str, torch.Tensor]], num_experts: int
) -> Iterator[tuple[str, torch.Tensor]]:
    """Fuse per-expert projections into the checkpoint layout: ``w13_weight``
    interleaves gate and up rows per expert, ``w2_weight`` stacks the down projections."""
    pending: dict[str, dict[tuple[str, int], torch.Tensor]] = {}
    for name, tensor in weights:
        match = _EXPERT.match(name)
        if match is None:
            yield name, tensor
            continue
        parts = pending.setdefault(match["prefix"], {})
        parts[(match["proj"], int(match["expert"]))] = tensor
        if len(parts) < 3 * num_experts:
            continue
        del pending[match["prefix"]]
        gate, up, down = (
            torch.stack([parts[(proj, e)] for e in range(num_experts)])
            for proj in ("gate_proj", "up_proj", "down_proj")
        )
        experts, rows, hidden = gate.shape
        yield (
            f"{match['prefix']}.w13_weight",
            torch.stack((gate, up), dim=2).reshape(experts, 2 * rows, hidden),
        )
        yield f"{match['prefix']}.w2_weight", down
    if pending:
        raise RuntimeError(f"incomplete expert exports: {sorted(pending)[:4]}")
