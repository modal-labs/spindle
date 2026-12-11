from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.multiprocessing as mp

from spindle.backends.miles_runtime import allgather_cp_lora


class Row:
    rollout_data = {"n_adapters": 3}

    def get_next(self, keys):
        return {"tokens": torch.zeros(1, 5), "adapter_slots": [2]}


def get_batch(data_iterator, keys, *args, allgather_cp=False, **kwargs):
    batch = data_iterator.get_next(keys)
    if allgather_cp and "adapter_slots" in batch:
        raise AssertionError("Miles rejects adapter slots under all-gather CP")
    return batch


def test_a_bshd_row_counts_its_local_chunk_for_its_adapter():
    model = SimpleNamespace(get_batch=get_batch)
    allgather_cp_lora.install(model)

    batch = model.get_batch(Row(), ["tokens"], None, "bshd", allgather_cp=True)
    assert batch["adapter_slots"] == [2]
    assert batch["adapter_token_counts"].tolist() == [0, 0, 5]

    batch = model.get_batch(Row(), ["tokens"], None, "bshd")
    assert "adapter_token_counts" not in batch


def test_thd_packed_batch_counts_per_cp_rank_adapter_tokens(monkeypatch) -> None:
    # Two packed sequences (slot 0: 10 tokens, slot 1: 5 tokens) + 1 trailing pad token = 16 global tokens across CP=2.
    class PackedRow:
        rollout_data = {"n_adapters": 3}

        def get_next(self, keys):
            return {
                "tokens": torch.zeros(1, 8),
                "cu_seqlens_host": (0, 10, 15, 16),
                "adapter_slots": [0, 1],
            }

    model = SimpleNamespace(get_batch=get_batch)
    allgather_cp_lora.install(model)

    monkeypatch.setattr(allgather_cp_lora, "_cp_rank", lambda: 0)
    rank0 = model.get_batch(PackedRow(), ["tokens"], None, "thd", allgather_cp=True)
    assert rank0["adapter_token_counts"].tolist() == [8, 0, 0]

    monkeypatch.setattr(allgather_cp_lora, "_cp_rank", lambda: 1)
    rank1 = model.get_batch(PackedRow(), ["tokens"], None, "thd", allgather_cp=True)
    # Rank 1 owns global [8, 16): 2 tokens of slot 0, 5 tokens of slot 1, + 1 trailing pad token attributed to last slot.
    assert rank1["adapter_token_counts"].tolist() == [2, 6, 0]


def _make_stub_tinker_losses():
    def _gather_per_datum_outputs(args, batch, log_probs, per_datum_losses):
        return []

    def _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses):
        if any(log_prob.numel() for log_prob in log_probs):
            loss = torch.stack(per_datum_losses).sum()
        else:
            loss = logits[..., :0].sum(dtype=torch.float32)
        per_datum = _gather_per_datum_outputs(args, batch, log_probs, per_datum_losses)
        return loss, {"loss": loss.detach(), "per_datum": per_datum}

    return SimpleNamespace(
        _sum_loss_and_outputs=_sum_loss_and_outputs,
        _gather_per_datum_outputs=_gather_per_datum_outputs,
    )


def test_empty_rank_loss_fix_preserves_allgather_cp_backward_and_skips_v011():
    backward_calls: list[tuple[int, ...]] = []

    class _Collective(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @staticmethod
        def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
            backward_calls.append(tuple(grad.shape))
            return grad

    # Without the patch, an empty CP rank disconnects _Collective from backward.
    unpatched = _make_stub_tinker_losses()
    logits = torch.randn(1, 4, 8, requires_grad=True)
    empty_value = logits[:, 0:0, 0]
    full_resp = torch.zeros(1, requires_grad=True) + empty_value.sum() * 0
    all_cat = _Collective.apply(full_resp)
    empty_log_prob = all_cat[0:0]
    loss, _ = unpatched._sum_loss_and_outputs(
        SimpleNamespace(allgather_cp=True),
        {},
        logits,
        [empty_log_prob],
        [torch.zeros(())],
    )
    loss.backward()
    assert backward_calls == []

    # With the patch (idempotent across double-install), backward enters _Collective
    # and keeps both loss and logits.grad at zero on the empty rank.
    patched = _make_stub_tinker_losses()
    allgather_cp_lora.install_empty_rank_loss_fix(patched)
    allgather_cp_lora.install_empty_rank_loss_fix(patched)
    logits2 = torch.randn(1, 4, 8, requires_grad=True)
    empty_value2 = logits2[:, 0:0, 0]
    full_resp2 = torch.zeros(1, requires_grad=True) + empty_value2.sum() * 0
    all_cat2 = _Collective.apply(full_resp2)
    empty_log_prob2 = all_cat2[0:0]
    loss2, outputs2 = patched._sum_loss_and_outputs(
        SimpleNamespace(allgather_cp=True),
        {},
        logits2,
        [empty_log_prob2],
        [torch.zeros(())],
    )
    loss2.backward()
    assert backward_calls == [(1,)]
    assert loss2.item() == 0.0
    assert outputs2["loss"].item() == 0.0
    assert logits2.grad is not None and logits2.grad.abs().max().item() == 0.0

    # Miles v0.1.1 (no _gather_per_datum_outputs) is left untouched.
    def _v011_sum(batch, logits, log_probs, per_datum_losses):
        return torch.stack(per_datum_losses).sum(), {}

    v011 = SimpleNamespace(_sum_loss_and_outputs=_v011_sum)
    allgather_cp_lora.install_empty_rank_loss_fix(v011)
    assert v011._sum_loss_and_outputs is _v011_sum


def _cp2_empty_rank_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
    )
    try:
        cp_group = dist.new_group([0, 1])
        tinker_losses = _make_stub_tinker_losses()
        allgather_cp_lora.install_empty_rank_loss_fix(tinker_losses)

        logits = torch.full((1, 4, 4), float(rank + 1), requires_grad=True)
        # Replicate allgather_cp_redistribute on a 1-target row (rank 0 owns it, rank 1 is empty).
        if rank == 0:
            full_resp = logits[0, :1, 0]
        else:
            full_resp = torch.zeros(1, requires_grad=True) + logits[:, 0:0, 0].sum() * 0
        all_cat = dist_nn.all_reduce(full_resp, group=cp_group)
        local_log_prob = all_cat[:1] if rank == 0 else all_cat[0:0]
        per_datum_loss = -(local_log_prob.sum())

        loss, _ = tinker_losses._sum_loss_and_outputs(
            SimpleNamespace(allgather_cp=True),
            {},
            logits,
            [local_log_prob],
            [per_datum_loss],
        )
        loss.backward()
        assert logits.grad is not None
        if rank == 0:
            assert logits.grad[0, 0, 0].item() == -1.0
        else:
            assert logits.grad.abs().max().item() == 0.0
    finally:
        dist.destroy_process_group()


def test_cp2_empty_rank_backward_completes_without_deadlock(tmp_path: Path) -> None:
    rendezvous = str(tmp_path / "cp2.rendezvous")
    mp.spawn(_cp2_empty_rank_worker, args=(rendezvous,), nprocs=2, join=True)
