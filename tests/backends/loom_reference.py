"""Tiny CPU training models and an independent Transformers sampler."""

from __future__ import annotations

import inspect
import json
from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from loom._testing import small_gpt_oss_config
from loom.engine import PackedDocuments
from loom.kernels.attention._testing import reference_attention
from loom.layers import gated_delta
from loom.models import Model, build_model
from loom.models.gpt_oss import GptOss
from loom.models.qwen3 import Qwen3
from loom.models.qwen3_5 import attention
from loom.models.qwen3_5.model import Qwen3_5
from loom.models.qwen3_5.sparse import Qwen3_5Moe
from safetensors.torch import load_file
from stitch.types import VersionRef
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    Qwen3Config,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
)
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf_moe

from spindle.inference.bulletin import SnapshotBulletin
from spindle.patching import same_signature
from spindle.providers import SamplingTask


def gpt_oss(*, device: torch.device, dtype: torch.dtype) -> nn.Module:
    model = GptOss(small_gpt_oss_config(), device=device, dtype=dtype)
    return model.requires_grad_(False)


def qwen3(*, device: torch.device, dtype: torch.dtype) -> nn.Module:
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        use_cache=False,
    )
    return Qwen3(config, device=device, dtype=dtype).requires_grad_(False)


def _hybrid_config() -> dict[str, Any]:
    return dict(
        vocab_size=128,
        hidden_size=64,
        head_dim=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=False,
        use_cache=False,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2],
        },
    )


def qwen35(*, device: torch.device, dtype: torch.dtype) -> nn.Module:
    config = Qwen3_5TextConfig(**_hybrid_config(), intermediate_size=96)
    return Qwen3_5.dense(config).to(device=device, dtype=dtype).requires_grad_(False)


def qwen35_moe(*, device: torch.device, dtype: torch.dtype) -> nn.Module:
    config = Qwen3_5MoeTextConfig(
        **_hybrid_config(),
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model = Qwen3_5Moe.sparse(config, expert_range=None)
    for name, param in model.named_parameters():
        if ".mlp.experts." in name or ".mlp.gate.weight" in name:
            nn.init.normal_(param, std=0.02)
    return model.to(device=device, dtype=dtype).requires_grad_(False)


@same_signature(attention.rms_norm)
def _norm(
    x: Tensor,
    gain: Tensor,
    eps: float,
    *,
    rotary: tuple[Tensor, Tensor] | None = None,
    zero_centered: bool = False,
) -> Tensor:
    assert zero_centered
    y = F.rms_norm(x, gain.shape, 1 + gain, eps)
    return (
        y
        if rotary is None
        else hf.apply_rotary_pos_emb(y, y, *rotary, unsqueeze_dim=2)[0]
    )


@same_signature(gated_delta.gated_norm)
def _gate(out: Tensor, z: Tensor, norm: nn.RMSNorm, activation: str) -> Tensor:
    assert activation == "silu"
    return norm(out).flatten(-2) * F.silu(z)


@same_signature(gated_delta.delta_scan)
def _scan(
    qkv: Tensor,
    weight: Tensor,
    channels: tuple[int, int, int],
    a: Tensor,
    b: Tensor,
    log_decay: Tensor,
    dt_bias: Tensor,
    key_dim: int,
    value_dim: int,
    packed: PackedDocuments | None,
    cp: object,
    *,
    lower_bound: float | None = None,
    state: object = None,
) -> Tensor:
    assert cp is None and lower_bound is None and state is None
    widths = packed.physical_lengths if packed else (qkv.size(1),)
    outputs = []
    for row, decay, beta in zip(
        qkv.split(widths, 1), a.split(widths, 1), b.split(widths, 1), strict=True
    ):
        conv = inspect.unwrap(hf.causal_conv1d_fn)(
            row.transpose(1, 2), weight[:, 0], activation="silu"
        )
        q, k, v = conv.transpose(1, 2).split(channels, -1)
        result, _ = inspect.unwrap(hf.torch_recurrent_gated_delta_rule)(
            q.unflatten(-1, (-1, key_dim)),
            k.unflatten(-1, (-1, key_dim)),
            v.unflatten(-1, (-1, value_dim)),
            g=-log_decay.exp() * F.softplus(decay + dt_bias),
            beta=beta.sigmoid(),
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(result)
    return torch.cat(outputs, dim=1)


@contextmanager
def cpu_models(kind: str) -> Generator[tuple[Model, nn.Module], None, None]:
    hybrid = hf_moe if kind == "qwen35_moe" else hf
    # Transformers dispatches to installed CUDA kernels even for CPU tensors.
    with (
        torch.random.fork_rng(devices=[]),
        reference_attention(),
        patch.object(attention, "rms_norm", _norm),
        patch.object(gated_delta, "gated_norm", _gate),
        patch.object(gated_delta, "delta_scan", _scan),
        patch.object(
            hybrid,
            "torch_chunk_gated_delta_rule",
            inspect.unwrap(hybrid.torch_chunk_gated_delta_rule),
        ),
        patch.object(
            hybrid, "causal_conv1d_fn", inspect.unwrap(hybrid.causal_conv1d_fn)
        ),
    ):
        spec = f"{__name__}:{kind}"
        torch.manual_seed(17)
        model = build_model(
            spec, device="cpu", dtype=torch.float32, num_adapters=2, max_lora_rank=8
        )
        torch.manual_seed(17)
        base = build_model(spec, device="cpu", dtype=torch.float32)
        sampler = AutoModelForCausalLM.from_config(
            base.backbone.config, attn_implementation="eager"
        )
        state = {}
        for name, value in base.state_dict().items():
            if kind == "qwen35_moe" and name.endswith(".experts.gate_up_proj"):
                value = value.unflatten(1, (-1, 2)).transpose(1, 2).flatten(1, 2)
            state[name.replace("model.language_model.", "model.")] = value
        sampler.load_state_dict(state)
        assert isinstance(model, Model)
        yield model, sampler.eval()


@torch.no_grad()
def _merge(base: nn.Module, path: Path) -> nn.Module:
    config = json.loads((path / "adapter_config.json").read_text())
    weights = load_file(path / "adapter_model.safetensors")
    merged = deepcopy(base)
    for key, a in weights.items():
        if not key.endswith(".lora_A.weight"):
            continue
        stem = key.removesuffix(".lora_A.weight")
        b = weights[stem + ".lora_B.weight"]
        delta = (b @ a) * (config["lora_alpha"] / config["r"])
        name = stem.removeprefix("base_model.model.").replace(
            "model.language_model.", "model."
        )
        if ".experts." not in name:
            merged.get_parameter(name + ".weight").add_(delta)
            continue
        # GPT-OSS stores transposed expert weights and interleaves gate and up.
        layer, proj = name.rsplit(".", 1)
        bank = merged.get_submodule(layer)
        transposed = base.config.model_type == "gpt_oss"
        if proj == "down_proj":
            bank.down_proj.add_(delta.mT if transposed else delta)
        else:
            assert proj in ("gate_proj", "up_proj")
            offset = int(proj == "up_proj")
            if transposed:
                bank.gate_up_proj[..., offset::2].add_(delta.mT)
            else:
                bank.gate_up_proj.chunk(2, dim=1)[offset].add_(delta)
    return merged


class Sampler:
    def __init__(self, base: nn.Module, bulletin: SnapshotBulletin) -> None:
        self.base = base
        self.bulletin = bulletin

    async def __call__(self, task: SamplingTask) -> object:
        assert task.model_id is not None and task.publish_version is not None
        path = self.bulletin.resolve(VersionRef(task.model_id, task.publish_version))
        model = _merge(self.base, path)
        (prompt,) = task.payload["prompt"]["chunks"]
        params = task.payload["sampling_params"]
        assert params["max_tokens"] == 1
        with torch.no_grad():
            logits = model(torch.tensor([prompt["tokens"]])).logits[0, -1]
        tokens = torch.multinomial(
            logits.softmax(-1),
            task.payload["num_samples"],
            replacement=True,
            generator=torch.Generator().manual_seed(params["seed"]),
        )
        scores = logits.log_softmax(-1)[tokens]
        return {
            "type": "sample",
            "sequences": [
                {"stop_reason": "length", "tokens": [token], "logprobs": [score]}
                for token, score in zip(tokens.tolist(), scores.tolist(), strict=True)
            ],
        }
