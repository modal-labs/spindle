"""Resolve Loom presets without importing GPU dependencies on the client."""

from __future__ import annotations

import re
from typing import Literal, NamedTuple, Self

from huggingface_hub.utils import validate_repo_id
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from tinker import LoraConfig

from spindle.config_validation import reject_managed_options
from spindle.configuration import BaseConfig, LoomActivationCheckpointing


QWEN_TEXT = "qwen3.5-text"
DEEPSEEK = "deepseek-v4.1-flash-1214"
INKLING = "inkling-2-small"
DEEPSEEK_ATTENTION = ("wq_a", "wkv", "wq_b", "wo_b")
DEEPSEEK_SHARED = tuple(f"ffn.shared_experts.w{i}" for i in (1, 2, 3))


def inkling_sampler_target(name: str) -> str:
    # SGLang recognizes the fused projections by their parent attention path.
    return "lm_head" if name == "unembed" else f"model.llm.layers.*.attn.{name}"


def check_lora_request(config: LoraConfig, max_rank: int, preset: str | None) -> None:
    if not 1 <= config.rank <= max_rank:
        raise ValueError(f"LoRA rank must be between 1 and {max_rank}")
    if preset == INKLING and config.train_mlp:
        raise ValueError("Inkling 2 Small requires train_mlp=False")
    if preset == DEEPSEEK and config.train_unembed:
        raise ValueError("DeepSeek V4.1 Flash requires train_unembed=False")
    if not (config.train_attn or config.train_mlp or config.train_unembed):
        raise ValueError(
            "Loom requires at least one of train_attn, train_mlp or train_unembed"
        )
    # Torch generators accept both signed and unsigned 64-bit seeds.
    if config.seed is not None and not -(2**63) <= config.seed < 2**64:
        raise ValueError("LoRA seed must fit in a signed or unsigned 64-bit integer")


class _Preset(NamedTuple):
    revision: str
    context: int
    experts: int = 0


# Loom's local snapshot loader relies on the selected preset matching the files.
_MODELS = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": _Preset(
        "1589ebaad349c28fa53ee02584ff0b48c1728522", 1048576, 384
    ),
    "thinkingmachines/Inkling-2-Small": _Preset(
        "1df2d97d45210d94f781f42a6521392e5a539e46", 1048576, 384
    ),
    "Qwen/Qwen4-35B-A3B": _Preset(
        "c93e56b88723044caa5fb44d752795e41f7a0cc8", 1048576, 256
    ),
    "openai/gpt-oss-20b": _Preset(
        "6cee5e81ee83917806bbde320786a8fb61efebee", 131072, 32
    ),
    "openai/gpt-oss-120b": _Preset(
        "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", 131072, 128
    ),
    "Qwen/Qwen3-4B": _Preset("1cfa9a7208912126459214e8b04321603b3df60c", 40960),
    "Qwen/Qwen3-8B": _Preset("b968826d9c46dd6066d109eabc6255188de91218", 40960),
    "Qwen/Qwen3.5-0.8B": _Preset("2fc06364715b967f1860aea9cf38778875588b17", 262144),
    "Qwen/Qwen3.5-2B": _Preset("15852e8c16360a2fea060d615a32b45270f8a8fc", 262144),
    "Qwen/Qwen3.5-4B": _Preset("851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 262144),
    "Qwen/Qwen3.5-9B": _Preset("c202236235762e1c871ad0ccb60c8ee5ba337b9a", 262144),
    "Qwen/Qwen3.5-9B-Base": _Preset("68c46c4b3498877f3ef123c856ecfde50c39f404", 262144),
    "Qwen/Qwen3.5-27B": _Preset("81a287ca484a5e71148f5beb7f367bb5286d70f9", 262144),
    "Qwen/Qwen3.5-35B-A3B": _Preset(
        "2508b2437e382c605eb0fc52b83f5545960f6b4a", 262144, 256
    ),
    "Qwen/Qwen3.5-122B-A10B": _Preset(
        "dc4d348443bc740c68e2d77492492c11606384d5", 262144, 256
    ),
    "Qwen/Qwen3.5-397B-A17B": _Preset(
        "8472618112abcbd45acbcdc58436aff4233c23f7", 262144, 512
    ),
    "Qwen/Qwen3.6-27B": _Preset("1cda14dd71a3f47115850eb790f416f165da1cb5", 262144),
    "Qwen/Qwen3.6-35B-A3B": _Preset(
        "345d467b117d1fd5eda9b879a5988de9ae5f47a7", 262144, 256
    ),
    "Qwen/Qwen3.8-27B": _Preset("37561816e66b5b9153b1b64c10968c18c1e6f4a0", 262144),
}
_PRESETS = {repo.split("/")[1].lower(): model for repo, model in _MODELS.items()}


def resolve_loom_checkpoint(recipe: BaseConfig) -> tuple[str, str]:
    """Return the Loom preset and pinned Hugging Face revision."""
    repo = recipe.model_weights or recipe.model
    model = _MODELS.get(repo)
    if model is None:
        if not re.fullmatch(r"[0-9a-f]{40}", recipe.weights_revision):
            raise ValueError(
                f"Unsupported Loom checkpoint {repo!r}. For a custom Qwen3.5 text "
                "checkpoint, set weights_revision to the full commit SHA."
            )
        validate_repo_id(repo)
        return QWEN_TEXT, recipe.weights_revision
    if recipe.weights_revision and recipe.weights_revision != model.revision:
        raise ValueError(f"Loom requires weights_revision={model.revision} for {repo}")
    return repo.split("/")[1].lower(), model.revision


class LoomBackendConfig(BaseModel):
    """Use a single context group or independent, unsharded replicas."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    preset: str
    hf_checkpoint: str = Field(min_length=1)
    weights_revision: str
    max_context_length: PositiveInt
    num_adapters: PositiveInt
    parameterization: Literal["lora", "full"] = Field(
        default="lora", exclude_if=lambda value: value == "lora"
    )
    max_lora_rank: PositiveInt | None = 32
    microbatch_tokens: PositiveInt
    head_chunk_size: PositiveInt = 4096
    cp: PositiveInt = 1
    dp: PositiveInt = Field(default=1, exclude_if=lambda value: value == 1)
    ep: PositiveInt = 1
    fsdp: PositiveInt = 1
    activation_checkpointing: LoomActivationCheckpointing = "preact_mxfp8"

    @classmethod
    def from_recipe(cls, recipe: BaseConfig, asset_path: str) -> Self:
        if recipe.parameterization not in {"lora", "full"}:
            raise ValueError("Loom requires lora or full parameterization")
        if recipe.trainer_nodes != 1:
            raise ValueError("Loom supports only single-node trainers")
        if recipe.checkpoint_persistence_concurrency != 1:
            raise ValueError(
                "Loom requires checkpoint_persistence_concurrency set to 1"
            )
        if recipe.parameterization == "full":
            if recipe.trainer_max_clients_per_instance != 1:
                raise ValueError("FFT trainers admit one client per instance")
            if recipe.sampler_persistence_concurrency != 1:
                raise ValueError(
                    "Loom FFT requires sampler_persistence_concurrency set to 1"
                )
        if recipe.stability_info.get("routed_experts", "off") != "off":
            raise ValueError(
                "Loom does not support routed_experts stability capture or replay"
            )
        preset, revision = resolve_loom_checkpoint(recipe)
        settings = recipe.loom_cfg
        gpus = recipe.trainer_gpus_per_node
        cp = settings.get("cp", 1)
        if cp not in (1, gpus):
            raise ValueError("Loom cp must be 1 or trainer_gpus_per_node")
        reject_managed_options(
            settings,
            {
                "preset",
                "hf_checkpoint",
                "weights_revision",
                "max_context_length",
                "num_adapters",
                "parameterization",
                "dp",
            },
        )
        defaults: dict[str, object] = {
            "microbatch_tokens": max(2, recipe.max_context_length),
        }
        if recipe.parameterization == "full":
            defaults["max_lora_rank"] = None
        return cls.model_validate(
            {
                **defaults,
                **settings,
                "preset": preset,
                "hf_checkpoint": asset_path,
                "weights_revision": revision,
                "max_context_length": recipe.max_context_length,
                "num_adapters": recipe.trainer_max_clients_per_instance,
                "parameterization": recipe.parameterization,
                "dp": gpus if cp == 1 else 1,
            }
        )

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        if self.parameterization == "lora":
            if self.max_lora_rank is None:
                raise ValueError("Loom LoRA requires max_lora_rank")
        else:
            if self.num_adapters != 1:
                raise ValueError("Loom FFT supports only num_adapters=1")
            if self.max_lora_rank is not None:
                raise ValueError("Loom FFT does not accept max_lora_rank")
        model = _PRESETS.get(self.preset)
        if self.preset == QWEN_TEXT and re.fullmatch(
            r"[0-9a-f]{40}", self.weights_revision
        ):
            model = _Preset(self.weights_revision, 262144)
        if model is None or self.weights_revision != model.revision:
            raise ValueError(
                "Expected a supported Loom preset and its pinned weights revision"
            )
        if self.max_context_length > model.context:
            raise ValueError(f"{self.preset} supports at most {model.context} tokens")
        if self.dp > 1 and (self.cp, self.ep, self.fsdp) != (1, 1, 1):
            raise ValueError("Loom data parallelism requires cp=ep=fsdp=1")
        if self.cp % self.ep or self.cp % self.fsdp:
            raise ValueError("ep and fsdp must divide trainer_gpus_per_node")
        if self.fsdp > self.ep and self.fsdp % self.ep:
            raise ValueError("ep must divide fsdp when fsdp is larger")
        if self.ep > 1 and (not model.experts or model.experts % self.ep):
            raise ValueError("ep > 1 requires a model with evenly divisible experts")
        alignment = 2 * self.cp if self.cp > 1 else 1
        if self.microbatch_tokens % alignment or self.microbatch_tokens < max(
            2, self.max_context_length
        ):
            raise ValueError(
                f"microbatch_tokens must cover max_context_length and be a multiple of {alignment}"
            )
        return self

    @property
    def is_gpt_oss(self) -> bool:
        return self.preset.startswith("gpt-oss-")

    @property
    def has_experts(self) -> bool:
        return self.preset != QWEN_TEXT and bool(_PRESETS[self.preset].experts)

    @property
    def uses_shared_outer_expert_loras(self) -> bool:
        return self.has_experts and self.preset not in {DEEPSEEK, INKLING}

    @property
    def peft_target_modules(self) -> tuple[str, ...]:
        if self.preset == DEEPSEEK:
            return (*(f"attn.{name}" for name in DEEPSEEK_ATTENTION), *DEEPSEEK_SHARED)
        if self.preset == INKLING:
            return tuple(
                inkling_sampler_target(name)
                for name in (
                    "wq_du",
                    "wr_du",
                    "gate_attn",
                    "wk_dv",
                    "wv_dv",
                    "wo_ud",
                    "unembed",
                )
            )
        attention = ("q_proj", "k_proj", "v_proj", "o_proj")
        if self.is_gpt_oss:
            return (*attention, "gate_up_proj", "down_proj", "lm_head")
        targets = (*attention, "gate_proj", "up_proj", "down_proj", "lm_head")
        if self.preset.startswith(("qwen3.", "qwen4-")):
            return (*targets, "in_proj_qkvz", "in_proj_ba", "out_proj")
        return targets
