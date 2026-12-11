"""Miles rejects adapter slots under all-gather context parallelism. With bshd
rows or contiguous packed thd streams, each CP rank holds a known contiguous
slice of the token stream, so Spindle can count each adapter's local tokens.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import torch


def _cp_rank() -> int:
    from miles.backends.training_utils.parallel import get_parallel_state

    return int(get_parallel_state().cp.rank)


class _SlotlessIterator:
    """Hide adapter slots from Miles' get_batch and keep them for the caller."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.slots = None

    def get_next(self, keys: Any) -> Any:
        batch = self._inner.get_next(keys)
        self.slots = batch.pop("adapter_slots", None)
        return batch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def install(megatron_model: Any) -> None:
    original = megatron_model.get_batch
    if getattr(original, "__spindle_allgather_cp_lora__", False):
        return

    def get_batch(
        data_iterator: Any,
        keys: Any,
        *args: Any,
        allgather_cp: bool = False,
        **kwargs: Any,
    ) -> Any:
        qkv_format = args[1] if len(args) > 1 else kwargs.get("qkv_format", "thd")
        if not (allgather_cp and qkv_format in {"bshd", "thd"}):
            return original(
                data_iterator, keys, *args, allgather_cp=allgather_cp, **kwargs
            )
        wrapped = _SlotlessIterator(data_iterator)
        batch = original(wrapped, keys, *args, allgather_cp=allgather_cp, **kwargs)
        if wrapped.slots is not None:
            slots = wrapped.slots
            if not all(slots[i] <= slots[i + 1] for i in range(len(slots) - 1)):
                raise AssertionError(
                    f"adapter_slots not sorted in micro-batch: {slots}"
                )
            tokens = batch["tokens"]
            counts = [0] * int(data_iterator.rollout_data["n_adapters"])
            if qkv_format == "bshd":
                for slot in slots:
                    counts[slot] += int(tokens.size(1))
            else:
                local_len = int(tokens.numel())
                piece_start = _cp_rank() * local_len
                piece_end = piece_start + local_len
                cu_seqlens = batch["cu_seqlens_host"]
                for slot, (start, end) in zip(
                    slots, pairwise(cu_seqlens[: len(slots) + 1]), strict=True
                ):
                    counts[slot] += max(
                        0, min(int(end), piece_end) - max(int(start), piece_start)
                    )
                counts[slots[-1]] += local_len - sum(counts)
            batch["adapter_slots"] = slots
            batch["adapter_token_counts"] = torch.tensor(
                counts, dtype=torch.int32, device=tokens.device
            )
        return batch

    get_batch.__spindle_allgather_cp_lora__ = True  # type: ignore[attr-defined]
    megatron_model.get_batch = get_batch


def install_empty_rank_loss_fix(tinker_losses: Any) -> None:
    """Keep empty CP ranks' log_probs attached to backward so allgather_cp all-reduce never deadlocks."""
    original = getattr(tinker_losses, "_sum_loss_and_outputs", None)
    if original is None or getattr(original, "__spindle_allgather_cp_loss__", False):
        return
    # Miles v0.1.1 uses a 4-arg _sum_loss_and_outputs without CP logprob gathering.
    if not hasattr(tinker_losses, "_gather_per_datum_outputs"):
        return

    def _sum_loss_and_outputs(
        args: Any,
        batch: Any,
        logits: torch.Tensor,
        log_probs: list[torch.Tensor],
        per_datum_losses: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        loss, outputs = original(args, batch, logits, log_probs, per_datum_losses)
        if log_probs and not any(log_prob.numel() for log_prob in log_probs):
            # Keep both logits (from original) and log_probs (allgather_cp all-reduce) in backward.
            loss = sum(
                (log_prob.sum(dtype=torch.float32) * 0.0 for log_prob in log_probs),
                loss,
            )
        return loss, outputs

    _sum_loss_and_outputs.__spindle_allgather_cp_loss__ = True  # type: ignore[attr-defined]
    tinker_losses._sum_loss_and_outputs = _sum_loss_and_outputs
