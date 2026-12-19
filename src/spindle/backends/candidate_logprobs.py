"""Score candidate labels with one vocabulary-parallel softmax."""

from __future__ import annotations

import torch
import torch.distributed as dist

try:
    # Triton is GPU-only and absent on CPU unit test hosts.
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_SCATTER_K_BLOCK = 256

if triton is not None:

    @triton.jit
    def _scatter_active_weights_kernel(
        targets_ptr: torch.Tensor,
        weights_ptr: torch.Tensor,
        grad_ptr: torch.Tensor,
        start: int,
        v_local: int,
        grad_stride: int,
        k_width: int,
        k_tiles: int,
        BLOCK_K: tl.constexpr,
    ) -> None:
        # Skip zero-weight CSR prompt rows so inactive ID-0 entries never contend on atomics.
        pid = tl.program_id(0)
        row = pid // k_tiles
        k = (pid % k_tiles) * BLOCK_K + tl.arange(0, BLOCK_K)
        in_k = k < k_width
        idx = row.to(tl.int64) * k_width + k
        w = tl.load(weights_ptr + idx, mask=in_k, other=0.0).to(tl.float32)
        active = in_k & (w != 0.0)
        label = tl.load(targets_ptr + idx, mask=active, other=-100).to(tl.int64)
        local = label - start
        valid = active & (local >= 0) & (local < v_local)
        tl.atomic_add(grad_ptr + row.to(tl.int64) * grad_stride + local, -w, mask=valid)


def _scatter_neg_weights(
    grad_chunk: torch.Tensor,
    targets: torch.Tensor,
    valid_w: torch.Tensor,
    local: torch.Tensor,
    outside: torch.Tensor,
    start: int,
) -> None:
    rows, v_local = grad_chunk.shape
    k = targets.size(1)
    if rows == 0 or k == 0:
        return
    if grad_chunk.is_cuda and grad_chunk.stride(1) == 1 and triton is not None:
        k_tiles = triton.cdiv(k, _SCATTER_K_BLOCK)
        with torch.cuda.device(grad_chunk.device):
            _scatter_active_weights_kernel[(rows * k_tiles,)](
                targets.contiguous(),
                valid_w.contiguous(),
                grad_chunk,
                start,
                v_local,
                grad_chunk.stride(0),
                k,
                k_tiles,
                _SCATTER_K_BLOCK,
                num_warps=4,
            )
        return
    grad_chunk.scatter_add_(-1, local, (-valid_w).masked_fill(outside, 0.0))


class CandidateLogProbs(torch.autograd.Function):
    """Log probabilities of K label columns from vocabulary-parallel logits [T, V/TP].

    Consumes ``logits`` in place when already FP32, like Megatron's vocab-parallel cross entropy.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        world = (
            dist.get_world_size(group)
            if group is not None and dist.is_initialized()
            else 1
        )
        logits_dtype = logits.dtype
        work = logits if logits_dtype == torch.float32 else logits.float()
        v_local = work.size(-1)
        start = (dist.get_rank(group) if world > 1 else 0) * v_local
        vocab_total = world * v_local
        logits_max = work.max(dim=-1, keepdim=True).values
        if world > 1:
            dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=group)
        work.sub_(logits_max)
        invalid = (targets < 0) | (targets >= vocab_total)
        outside = invalid | (targets < start) | (targets >= start + v_local)
        local = (targets - start).masked_fill(outside, 0)
        picked = work.gather(-1, local).masked_fill(outside, 0.0)
        softmax = work.exp_()
        sum_exp = softmax.sum(dim=-1, keepdim=True)
        if world > 1:
            dist.all_reduce(picked, group=group)
            dist.all_reduce(sum_exp, group=group)
        softmax.div_(sum_exp)
        ctx.logits_dtype = logits_dtype
        ctx.start = start
        ctx.save_for_backward(softmax, targets, local, outside, invalid)
        return (picked - sum_exp.log()).masked_fill(invalid, 0.0)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (grad,) = grad_outputs
        softmax, targets, local, outside, invalid = ctx.saved_tensors
        valid_grad = grad.float().masked_fill(invalid, 0.0)
        grad_logits = softmax.mul_(-valid_grad.sum(dim=-1, keepdim=True))
        _scatter_neg_weights(
            grad_logits,
            targets,
            -valid_grad,
            local,
            outside,
            ctx.start,
        )
        if grad_logits.dtype != ctx.logits_dtype:
            grad_logits = grad_logits.to(ctx.logits_dtype)
        return grad_logits, None, None


class PackedCandidateCrossEntropy(torch.autograd.Function):
    """Chunked, vocab-parallel multi-target cross entropy over packed response rows.

    Keeps FP32 softmax working buffers at O(chunk_size * V/TP) while storing the
    output gradient in ``logits.dtype`` and scaling it in place during backward.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        logits: torch.Tensor,
        row_indices: torch.Tensor,
        targets: torch.Tensor,
        eff_weights: torch.Tensor,
        datum_ids: torch.Tensor,
        num_datums: int,
        group: dist.ProcessGroup | None,
        temperature: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_logits = logits.squeeze(0)
        v_local = flat_logits.size(-1)
        total_rows = int(row_indices.numel())
        width = targets.size(1)
        world = (
            dist.get_world_size(group)
            if group is not None and dist.is_initialized()
            else 1
        )
        start = (dist.get_rank(group) if world > 1 else 0) * v_local
        end = start + v_local
        vocab_total = world * v_local
        needs_grad = ctx.needs_input_grad[0]

        out_logprobs = logits.new_empty((total_rows, width), dtype=torch.float32)
        row_losses = logits.new_empty((total_rows,), dtype=torch.float32)
        grad_logits = torch.zeros_like(logits) if needs_grad else None
        flat_grad = grad_logits.squeeze(0) if grad_logits is not None else None

        if temperature <= 0:
            raise ValueError("temperature must be positive")
        step = chunk_size if chunk_size > 0 else max(total_rows, 1)
        scale_temp = temperature != 1.0
        for s in range(0, total_rows, step):
            e = min(s + step, total_rows)
            r_idx = row_indices[s:e]
            chunk = flat_logits.index_select(0, r_idx).float()
            if scale_temp:
                chunk.div_(temperature)
            c_targets = targets[s:e]
            c_weights = eff_weights[s:e]

            logits_max = chunk.max(dim=-1, keepdim=True).values
            if world > 1:
                dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=group)
            chunk.sub_(logits_max)
            invalid = (c_targets < 0) | (c_targets >= vocab_total)
            outside = invalid | (c_targets < start) | (c_targets >= end)
            local = (c_targets - start).masked_fill(outside, 0)
            picked = chunk.gather(-1, local).masked_fill(outside, 0.0)
            softmax = chunk.exp_()
            sum_exp = softmax.sum(dim=-1, keepdim=True)
            if world > 1:
                dist.all_reduce(picked, group=group)
                dist.all_reduce(sum_exp, group=group)
            c_lp = (picked - sum_exp.log()).masked_fill(invalid, 0.0)
            out_logprobs[s:e] = c_lp
            valid_w = c_weights.masked_fill(invalid, 0.0)
            row_losses[s:e] = -(c_lp * valid_w).sum(dim=-1)

            if flat_grad is not None:
                softmax.div_(sum_exp)
                grad_chunk = softmax.mul_(valid_w.sum(dim=-1, keepdim=True))
                _scatter_neg_weights(
                    grad_chunk, c_targets, valid_w, local, outside, start
                )
                if scale_temp:
                    grad_chunk.div_(temperature)
                flat_grad.index_copy_(0, r_idx, grad_chunk.to(logits.dtype))

        per_datum_losses = logits.new_zeros((num_datums,), dtype=torch.float32)
        if total_rows > 0:
            per_datum_losses.index_add_(0, datum_ids, row_losses)
        total_loss = per_datum_losses.sum()

        ctx.chunk_size = step
        if grad_logits is not None:
            ctx.save_for_backward(grad_logits)
        ctx.mark_non_differentiable(per_datum_losses, out_logprobs)
        return total_loss, per_datum_losses, out_logprobs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None, None]:
        if not ctx.saved_tensors:
            return (None, None, None, None, None, None, None, None, None)
        grad_loss = grad_outputs[0]
        (grad_logits,) = ctx.saved_tensors
        scale = grad_loss.float()
        flat_grad = grad_logits.squeeze(0)
        step = int(ctx.chunk_size)
        if grad_logits.dtype == torch.float32:
            flat_grad.mul_(scale)
        else:
            for s in range(0, flat_grad.size(0), step):
                e = min(s + step, flat_grad.size(0))
                slab = flat_grad[s:e]
                slab.copy_(slab.float().mul_(scale).to(slab.dtype))
        return grad_logits, None, None, None, None, None, None, None, None
