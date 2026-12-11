"""Miles rejects adapter slots under all-gather context parallelism. With bshd
and one row per micro-batch, each CP rank holds one contiguous chunk of the row,
so the row's adapter gets that chunk's length in tokens.
"""

from __future__ import annotations

from typing import Any

import torch


class _SlotlessIterator:
    """Hide adapter slots from Miles' get_batch and keep them for the caller."""

    def __init__(self, inner):
        self._inner = inner
        self.slots = None

    def get_next(self, keys):
        batch = self._inner.get_next(keys)
        self.slots = batch.pop("adapter_slots", None)
        return batch

    def __getattr__(self, name):
        return getattr(self._inner, name)


def install(megatron_model) -> None:
    original = megatron_model.get_batch
    if getattr(original, "__spindle_allgather_cp_lora__", False):
        return

    def get_batch(data_iterator, keys, *args, allgather_cp=False, **kwargs):
        qkv_format = args[1] if len(args) > 1 else kwargs.get("qkv_format", "thd")
        if not (allgather_cp and qkv_format == "bshd"):
            return original(
                data_iterator, keys, *args, allgather_cp=allgather_cp, **kwargs
            )
        wrapped = _SlotlessIterator(data_iterator)
        batch = original(wrapped, keys, *args, allgather_cp=allgather_cp, **kwargs)
        if wrapped.slots is not None:
            tokens = batch["tokens"]
            counts = torch.zeros(
                data_iterator.rollout_data["n_adapters"],
                dtype=torch.int32,
                device=tokens.device,
            )
            for slot in wrapped.slots:
                counts[slot] += tokens.size(1)
            batch["adapter_slots"] = wrapped.slots
            batch["adapter_token_counts"] = counts
        return batch

    get_batch.__spindle_allgather_cp_lora__ = True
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
