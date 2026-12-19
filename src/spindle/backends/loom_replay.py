"""Score centering and sampler-support replay losses for the Loom backend."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import replace
from itertools import repeat
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .score_centering import (
    is_head_tail,
    mis_weights,
    policy_objective,
    replay_logprobs,
)

if TYPE_CHECKING:
    from loom.layers.adapter_routing import AdapterRouting

try:
    # Loom is GPU-only and absent on CPU unit test hosts.
    from loom.hardware import training_gpu_family as _training_gpu_family
    from loom.kernels.logprobs import logprobs_extract as _loom_logprobs_extract
    from loom.layers.adapter_routing import (
        AdapterRouting as _AdapterRouting,
        ExpertBatch as _ExpertBatch,
        use_adapter_routing as _use_adapter_routing,
        use_expert_batch as _use_expert_batch,
    )
except ImportError:
    _training_gpu_family = None
    _loom_logprobs_extract = None
    _AdapterRouting = None
    _ExpertBatch = None
    _use_adapter_routing = None
    _use_expert_batch = None

_ENTROPY_SUBCHUNK_ROWS = 512
_LOGPROBS_EXTRACT_MAX_K = 256


def replay_diagnostic_keys(
    loss_fn: str, loss_config: Mapping[str, float]
) -> tuple[str, ...]:
    """Canonical diagnostic key order shared across chunks and CP ranks."""
    tail_metric = (
        "tis_clipped_fraction"
        if loss_fn == "score_centered_tis"
        else "mis_masked_fraction"
    )
    if loss_fn == "mis":
        return ("entropy", tail_metric)
    if is_head_tail(loss_config):
        return (
            "entropy",
            "sampler_trainer_kl",
            "sc_train_head_mass",
            "sc_rollout_head_mass",
            "sc_tail_ratio",
            tail_metric,
        )
    return ("entropy", "sampler_trainer_kl", tail_metric)


def extract_selected_logprobs(logits: Tensor, target_ids: Tensor) -> Tensor:
    """Gather exact FP32 full-vocab logprobs for [T, K] IDs (-100 ignored)."""
    if logits.is_cuda and _loom_logprobs_extract is not None:
        width = target_ids.size(1)
        if width <= _LOGPROBS_EXTRACT_MAX_K:
            return _loom_logprobs_extract(logits, target_ids)
        return torch.cat(
            [
                _loom_logprobs_extract(
                    logits, target_ids[:, start : start + _LOGPROBS_EXTRACT_MAX_K]
                )
                for start in range(0, width, _LOGPROBS_EXTRACT_MAX_K)
            ],
            dim=1,
        )
    ignore = target_ids == -100
    safe = target_ids.masked_fill(ignore, 0).long()
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    return log_probs.gather(1, safe).masked_fill(ignore, 0.0)


@torch.no_grad()
def _full_vocab_entropy(
    scaled_logits: Tensor, active_idx: Tensor | None = None
) -> Tensor:
    rows = active_idx.numel() if active_idx is not None else scaled_logits.size(0)
    if not rows:
        return scaled_logits.new_empty((0,), dtype=torch.float32)
    out = scaled_logits.new_empty((rows,), dtype=torch.float32)
    for start in range(0, rows, _ENTROPY_SUBCHUNK_ROWS):
        stop = min(start + _ENTROPY_SUBCHUNK_ROWS, rows)
        chunk = (
            scaled_logits.index_select(0, active_idx[start:stop])
            if active_idx is not None
            else scaled_logits[start:stop]
        )
        log_p = torch.nn.functional.log_softmax(chunk, dim=-1)
        p = log_p.exp()
        out[start:stop] = -torch.where(p > 0, p * log_p, 0.0).sum(dim=-1)
    return out


def _head_tail_replay_chunk(
    logits: Tensor,
    *,
    positions: Tensor,
    labels: Tensor,
    weights: Tensor,
    sampling_logprobs: Tensor,
    advantages: Tensor,
    sampling_mask_ids: Tensor,
    sampling_mask_offsets: Tensor,
    sampling_mask_logprobs: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
    compute_entropy: bool,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Compute arXiv:2609.20807 Eq. 14 head+tail score-centered loss on one chunk."""
    logits = logits.reshape(-1, logits.shape[-1])
    num_tokens, vocab_size = logits.shape
    starts = sampling_mask_offsets[positions]
    lengths = sampling_mask_offsets[positions + 1] - starts
    rows = torch.repeat_interleave(
        torch.arange(num_tokens, device=logits.device), lengths
    )
    local_offsets = lengths.cumsum(0) - lengths
    flat = torch.arange(rows.numel(), device=logits.device)
    source = starts[rows] + flat - local_offsets[rows]
    k_max = int(lengths.max().item()) if lengths.numel() else 0
    width = max(k_max, 1)
    head_ids = sampling_mask_ids.new_full((num_tokens, width), -100)
    head_logq = logits.new_zeros((num_tokens, width), dtype=torch.float32)
    if rows.numel():
        cols = flat - local_offsets[rows]
        head_ids[rows, cols] = sampling_mask_ids[source]
        head_logq[rows, cols] = sampling_mask_logprobs[source]

    flat_labels = labels.reshape(-1)
    valid_target = (lengths > 0) & (flat_labels >= 0) & (flat_labels < vocab_size)
    target_ids = torch.where(valid_target, flat_labels, -100)
    all_ids = torch.cat((target_ids.unsqueeze(-1), head_ids), dim=-1)

    temperature = float(loss_config.get("sampling_temperature", 1.0))
    scaled = logits.float() if temperature == 1.0 else logits.float() / temperature
    selected = extract_selected_logprobs(scaled, all_ids)
    sampled = selected[:, 0].float()
    train_head = selected[:, 1:].float()
    w = weights.float().reshape(-1)
    active_w = w.ne(0)
    rollout_f32 = torch.where(active_w, sampling_logprobs.float().reshape(-1), 0.0)
    safe_adv = torch.where(active_w, advantages.float().reshape(-1), 0.0)
    eff_adv = (safe_adv * w).detach()
    active = eff_adv != 0
    head_mask = (head_ids >= 0) & active_w.unsqueeze(-1)

    t_head = torch.where(
        head_mask,
        torch.where(
            ~active.unsqueeze(-1) & torch.isnan(train_head), -torch.inf, train_head
        ),
        0.0,
    )
    r_head = torch.where(
        head_mask,
        torch.where(
            ~active.unsqueeze(-1) & torch.isnan(head_logq), -torch.inf, head_logq
        ),
        0.0,
    )
    with torch.no_grad():
        p = t_head.detach().exp().masked_fill(~head_mask, 0.0)
        q = r_head.detach().exp().masked_fill(~head_mask, 0.0)
        p_mass = p.sum(-1)
        q_mass = q.sum(-1)
        eps = 1e-6
        rho = (1.0 - q_mass).clamp_min(eps) / (1.0 - p_mass).clamp_min(eps)
        log_ratio_head = t_head.detach() - r_head.detach()
        raw_log_ratio = sampled.detach() - rollout_f32
        log_ratio = torch.where(
            ~active & torch.isnan(raw_log_ratio), 0.0, raw_log_ratio
        )
        if loss_fn == "score_centered":
            head_mass = q
            alpha = rho
            weight = torch.ones_like(log_ratio)
        elif loss_fn == "score_centered_tis":
            tis_clip = float(loss_config.get("tis_clip", 2.0))
            head_mass = torch.minimum(p, tis_clip * q)
            alpha = (tis_clip * rho).clamp_max(1.0)
            weight = log_ratio.clamp(max=math.log(tis_clip)).exp()
        else:
            mis_low = float(loss_config.get("mis_low", 0.2))
            mis_high = float(loss_config.get("mis_high", 5.0))
            inside_head = (log_ratio_head >= math.log(mis_low)) & (
                log_ratio_head <= math.log(mis_high)
            )
            head_mass = torch.where(inside_head, p, 0.0)
            alpha = ((rho >= 1.0 / mis_high) & (rho <= 1.0 / mis_low)).to(p.dtype)
            inside = (log_ratio >= math.log(mis_low)) & (
                log_ratio <= math.log(mis_high)
            )
            weight = torch.where(
                active & torch.isnan(log_ratio),
                log_ratio,
                torch.where(inside, log_ratio.clamp(max=math.log(mis_high)).exp(), 0.0),
            )
        residual = head_mass - alpha.unsqueeze(-1) * p

    scored_head = torch.where((residual != 0) & torch.isfinite(t_head), t_head, 0.0)
    correction = (residual * scored_head).sum(-1)
    scored_sample = torch.where((weight != 0) & torch.isfinite(sampled), sampled, 0.0)
    token_losses = torch.where(
        active_w, -eff_adv * (weight * scored_sample - correction), 0.0
    )

    with torch.no_grad():
        active_tokens = active_w & (lengths > 0)
        entropy = logits.new_zeros((num_tokens,), dtype=torch.float32)
        if compute_entropy:
            active_idx = torch.nonzero(active_tokens, as_tuple=False).reshape(-1)
            if active_idx.numel():
                entropy.index_copy_(
                    0, active_idx, _full_vocab_entropy(scaled, active_idx)
                )
        q_head = torch.where(head_mask, head_logq.exp(), 0.0)
        head_kl = torch.where(
            head_mask & (q_head > 0), q_head * (head_logq - train_head.detach()), 0.0
        ).sum(-1)
        q_tail = (1.0 - q_mass).clamp_min(0.0)
        tail_kl = torch.where(q_tail > 1e-6, q_tail * rho.clamp_min(1e-12).log(), 0.0)
        sampler_trainer_kl = torch.where(active_tokens, head_kl + tail_kl, 0.0)
        diagnostics: dict[str, Tensor] = {
            "entropy": entropy,
            "sampler_trainer_kl": sampler_trainer_kl,
            "sc_train_head_mass": p_mass,
            "sc_rollout_head_mass": q_mass,
            "sc_tail_ratio": rho,
        }
        if loss_fn == "score_centered_tis":
            tis_clip = float(loss_config.get("tis_clip", 2.0))
            diagnostics["tis_clipped_fraction"] = (
                (sampled.detach() - rollout_f32) > math.log(tis_clip)
            ).float()
        elif loss_fn == "score_centered_mis":
            diagnostics["mis_masked_fraction"] = (weight == 0).float()
        else:
            diagnostics["mis_masked_fraction"] = (
                mis_weights(
                    sampled.detach() - rollout_f32,
                    float(loss_config.get("mis_low", 0.2)),
                    float(loss_config.get("mis_high", 5.0)),
                )
                == 0
            ).float()
    return sampled, token_losses, diagnostics


def compute_replay_loss_chunk(
    logits: Tensor,
    *,
    positions: Tensor,
    labels: Tensor,
    weights: Tensor,
    sampling_logprobs: Tensor,
    advantages: Tensor,
    sampling_mask_ids: Tensor,
    sampling_mask_offsets: Tensor,
    sampling_mask_logprobs: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
    compute_entropy: bool = True,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Compute exact-support or head+tail replay loss and diagnostics on one chunk."""
    if is_head_tail(loss_config):
        return _head_tail_replay_chunk(
            logits,
            positions=positions,
            labels=labels,
            weights=weights,
            sampling_logprobs=sampling_logprobs,
            advantages=advantages,
            sampling_mask_ids=sampling_mask_ids,
            sampling_mask_offsets=sampling_mask_offsets,
            sampling_mask_logprobs=sampling_mask_logprobs,
            loss_fn=loss_fn,
            loss_config=loss_config,
            compute_entropy=compute_entropy,
        )
    w = weights.float().reshape(-1)
    active_w = w.ne(0)
    safe_old_lp = torch.where(active_w, sampling_logprobs.float().reshape(-1), 0.0)
    safe_adv = torch.where(active_w, advantages.float().reshape(-1), 0.0)
    local_batch: dict[str, Any] = {
        "token_indices": positions,
        "labels": labels,
        "sampling_logprobs": safe_old_lp,
        "sampling_mask_ids": sampling_mask_ids,
        "sampling_mask_offsets": sampling_mask_offsets,
        "loss_name": loss_fn,
        "loss_config": loss_config,
    }
    if loss_fn != "mis":
        local_batch["sampling_mask_logprobs"] = sampling_mask_logprobs
    sampled, correction, diagnostics = replay_logprobs(logits, local_batch)
    objective = policy_objective(sampled, correction, safe_old_lp, loss_fn, loss_config)
    token_losses = torch.where(active_w, -objective * safe_adv * w, 0.0)
    return sampled, token_losses, diagnostics


def _finalize_chunk_logits(
    logits: Tensor, vocab_size: int | None, softcap: float | None
) -> Tensor:
    width = logits.size(-1)
    if vocab_size is not None:
        if not 1 <= vocab_size <= width:
            raise ValueError(f"vocab_size must be between 1 and {width}")
        if vocab_size != width:
            logits = logits[..., :vocab_size]
    if softcap is not None:
        if not (math.isfinite(softcap) and softcap > 0):
            raise ValueError("softcap must be finite and positive")
        logits = softcap * torch.tanh(logits.float() / softcap)
    return logits


def _make_replay_chunk_eval(
    *,
    lm_head: Callable[[Tensor], Tensor],
    use_routing: Callable[[Any], AbstractContextManager[None]] | None,
    vocab_size: int | None,
    softcap: float | None,
    sampling_mask_ids: Tensor,
    sampling_mask_offsets: Tensor,
    sampling_mask_logprobs: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
    diag_keys: tuple[str, ...],
) -> Callable[..., tuple[Tensor, ...]]:
    recomputing = False

    def _chunk_eval(
        c_rows: Tensor,
        c_positions: Tensor,
        c_labels: Tensor,
        c_weights: Tensor,
        c_old_lp: Tensor,
        c_adv: Tensor,
        c_route: object,
    ) -> tuple[Tensor, ...]:
        nonlocal recomputing
        compute_entropy = not recomputing
        recomputing = True
        route_ctx = (
            use_routing(c_route)
            if use_routing is not None and c_route is not None
            else nullcontext()
        )
        with route_ctx:
            raw_logits = lm_head(c_rows)
        logits = _finalize_chunk_logits(raw_logits, vocab_size, softcap)
        sampled, token_losses, diagnostics = compute_replay_loss_chunk(
            logits,
            positions=c_positions,
            labels=c_labels,
            weights=c_weights,
            sampling_logprobs=c_old_lp,
            advantages=c_adv,
            sampling_mask_ids=sampling_mask_ids,
            sampling_mask_offsets=sampling_mask_offsets,
            sampling_mask_logprobs=sampling_mask_logprobs,
            loss_fn=loss_fn,
            loss_config=loss_config,
            compute_entropy=compute_entropy,
        )
        return (
            token_losses,
            sampled.detach(),
            *(diagnostics[key].detach() for key in diag_keys),
        )

    return _chunk_eval


def _run_replay_forward(
    model: nn.Module,
    local_ids: Tensor,
    *,
    local_positions: Tensor,
    local_targets: Tensor,
    local_weights: Tensor,
    local_old_lp: Tensor,
    local_adv: Tensor,
    adapter_slots: AdapterRouting | Tensor | None,
    packed: object,
    context_parallel: object,
    sampling_mask_ids: Tensor,
    sampling_mask_offsets: Tensor,
    sampling_mask_logprobs: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
    head_chunk_size: int,
    backward: bool,
) -> tuple[Tensor, ...]:
    """Run forward_hidden + chunked lm_head replay loss inside one FSDP2 scope."""
    num_adapters = int(getattr(model, "num_adapters", 0))
    lora_adapters = getattr(model, "lora_adapters", ())
    routing: Any = None
    use_routing: Any = None
    if adapter_slots is not None and _AdapterRouting is not None:
        routing = (
            adapter_slots
            if isinstance(adapter_slots, _AdapterRouting)
            else _AdapterRouting.from_tokens(adapter_slots, local_ids, num_adapters)
        )
        for slot, _, _ in routing.spans:
            if lora_adapters and lora_adapters[slot] is None:
                raise ValueError(f"LoRA adapter slot {slot} is unloaded")
        use_routing = _use_adapter_routing

    lm_head: Any = model.lm_head
    raw_vocab = getattr(model, "vocab_size", None)
    vocab_size: int | None = raw_vocab if isinstance(raw_vocab, int) else None
    softcap: float | None = getattr(model, "logit_softcap", None)
    diag_keys = replay_diagnostic_keys(loss_fn, loss_config)
    forward_hidden: Any = model.forward_hidden

    with ExitStack() as stack:
        if routing is not None and use_routing is not None:
            stack.enter_context(use_routing(routing))
        graphs = getattr(model, "_moe_graphs", None)
        expert_lora_cap = int(getattr(model, "_expert_lora_capacity", 0))
        variable = (
            (num_adapters > 1 or getattr(model, "max_lora_rank", None) is not None)
            and expert_lora_cap > 0
            and _training_gpu_family is not None
            and _training_gpu_family(local_ids.device) is not None
        )
        ebatch: Any = None
        expert_parallel = getattr(model, "expert_parallel", None)
        if expert_parallel is not None and _ExpertBatch is not None:
            ep_group = expert_parallel.group
            same_pack = (
                context_parallel is not None
                and getattr(context_parallel, "group", None) is not None
                and context_parallel.group.size() % ep_group.size() == 0
            )
            ebatch = _ExpertBatch.prepare(
                ep_group,
                local_ids,
                local_ids.numel(),
                num_adapters=num_adapters,
                same_pack=same_pack,
                exact=graphs is not None and graphs.active and graphs.exact,
            )
        elif (
            variable or (graphs is not None and graphs.active)
        ) and _ExpertBatch is not None:
            active = tuple(slot for slot, _, _ in routing.spans) if routing else (0,)
            ebatch = _ExpertBatch(None, local_ids.numel(), active)
        if ebatch is not None and _use_expert_batch is not None:
            if variable:
                ebatch = replace(ebatch, reserved_rank=expert_lora_cap)
            stack.enter_context(
                _use_expert_batch(graphs.bind(ebatch) if graphs is not None else ebatch)
            )
        hidden: Tensor = forward_hidden(
            local_ids, packed=packed, context_parallel=context_parallel
        )

    states = hidden.reshape(-1, hidden.size(-1))
    total_local = states.size(0)
    chunk_size = head_chunk_size if head_chunk_size > 0 else max(total_local, 1)
    flat_targets = local_targets.reshape(-1)
    flat_weights = local_weights.reshape(-1)
    flat_old_lp = local_old_lp.reshape(-1)
    flat_adv = local_adv.reshape(-1)
    routes: Iterator[Any] = (
        routing.chunks(chunk_size)
        if routing is not None and use_routing is not None
        else repeat(None)
    )

    loss_parts: list[Tensor] = []
    lp_parts: list[Tensor] = []
    diag_parts: list[list[Tensor]] = [[] for _ in diag_keys]
    use_ckpt = backward and torch.is_grad_enabled()

    for rows, positions, labels, weights, old_lp, adv in zip(
        states.split(chunk_size),
        local_positions.split(chunk_size),
        flat_targets.split(chunk_size),
        flat_weights.split(chunk_size),
        flat_old_lp.split(chunk_size),
        flat_adv.split(chunk_size),
        strict=True,
    ):
        route = next(routes)
        chunk_eval = _make_replay_chunk_eval(
            lm_head=lm_head,
            use_routing=use_routing,
            vocab_size=vocab_size,
            softcap=softcap,
            sampling_mask_ids=sampling_mask_ids,
            sampling_mask_offsets=sampling_mask_offsets,
            sampling_mask_logprobs=sampling_mask_logprobs,
            loss_fn=loss_fn,
            loss_config=loss_config,
            diag_keys=diag_keys,
        )
        if use_ckpt:
            chunk_out = torch_checkpoint(
                chunk_eval,
                rows,
                positions,
                labels,
                weights,
                old_lp,
                adv,
                route,
                use_reentrant=False,
            )
        else:
            chunk_out = chunk_eval(rows, positions, labels, weights, old_lp, adv, route)
        assert isinstance(chunk_out, tuple)
        loss_parts.append(chunk_out[0])
        lp_parts.append(chunk_out[1])
        for idx, diag_tensor in enumerate(chunk_out[2:]):
            diag_parts[idx].append(diag_tensor)

    # Only element 0 retains grad_fn so FSDP2's post_forward attaches no orphan backward hooks.
    return (
        torch.cat(loss_parts),
        torch.cat(lp_parts).detach(),
        *(torch.cat(parts).detach() for parts in diag_parts),
    )


def bind_replay_forward(model: nn.Module) -> None:
    """Attach an FSDP2-aware replay forward method onto a Loom model instance."""
    if not (hasattr(model, "forward_hidden") and hasattr(model, "lm_head")):
        return
    model._spindle_forward_replay = MethodType(_run_replay_forward, model)
    if isinstance(model, FSDPModule):
        register_fsdp_forward_method(model, "_spindle_forward_replay")
