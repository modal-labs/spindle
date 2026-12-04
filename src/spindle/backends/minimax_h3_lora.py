"""Multi-LoRA training for the MiniMax-H3 video and audio transformer.

Clients send flow-matching examples as Tinker datums. Text encoding, VAE
encoding, patchifying and noising happen on the client, so a datum carries
the transformer's own inputs plus velocity targets in ``loss_fn_inputs`` and
an empty ``model_input``:

- float32: ``hidden_states`` [Nv, 96], ``audio_hidden_states`` [Na, 32],
  ``encoder_hidden_states`` [Nt, 5120], ``timestep`` [K] (the clean
  fraction 1 - sigma of each noise level, as MiniMax's pipelines pass it),
  ``video_target`` [Nv, 96], ``audio_target`` [Na, 32], and optional
  ``video_weight`` [Nv] / ``audio_weight`` [Na] row weights (zero on
  conditioning rows);
- int64: ``timestep_indices`` [S], ``token_tags`` [S], ``position_ids`` [S, 3],
  ``video_indices`` [Nv], ``audio_indices`` [Na], ``text_indices`` [Nt].

The loss is the row-weighted mean squared velocity error per modality,
summed over modalities and datums.
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal
import torch
from accelerate import init_empty_weights
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.loaders.single_file_utils import (
    convert_minimax_h3_transformer_checkpoint_to_diffusers,
)
from peft import LoraConfig as PeftLoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from tinker import (
    AdamParams,
    Datum,
    ForwardBackwardOutput,
    OptimStepResponse,
    TensorData,
)

from spindle.engine.spmd import DistributedExecutor, initialize_distributed_runtime

from .adapter_publication import CapturedAdapterSnapshot, persist_adapter_snapshot
from .deployment import H3_FAMILY_FOLDERS, H3_LORA_SLOTS
from .contract import Backend, ForwardBatch, ModelSpec, SamplerPublication

BATCHED_INPUTS = ("hidden_states", "audio_hidden_states", "encoder_hidden_states")
SHARED_INPUTS = (
    "timestep",
    "timestep_indices",
    "token_tags",
    "position_ids",
    "video_indices",
    "audio_indices",
    "text_indices",
)
MODALITIES = (("video", "sample"), ("audio", "audio_sample"))
ATTENTION_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0")
MLP_TARGETS = ("ff.net.0.proj", "ff.net.2")


@dataclass(frozen=True)
class H3BackendConfig:
    checkpoint_dir: Path
    hf_checkpoint: Path
    family: str = "ref2va"
    max_lora_slots: int = H3_LORA_SLOTS
    lora_alpha: int = 32
    gradient_checkpointing: bool = True

    @classmethod
    def from_env(cls) -> H3BackendConfig:
        value = json.loads(os.environ["SPINDLE_BACKEND_CONFIG"])
        settings = dict(value["minimax_h3"])
        return cls(
            checkpoint_dir=Path(value["checkpoint_dir"]),
            hf_checkpoint=Path(settings.pop("hf_checkpoint")),
            **settings,
        )


@dataclass
class AdapterState:
    slot: str
    spec: ModelSpec
    optimizer: torch.optim.AdamW
    accumulating: bool = False
    optimizer_step: int = 0


def load_transformer(weights_dir: Path, family: str) -> MiniMaxH3Transformer3DModel:
    """Build the diffusers transformer from MiniMax's original checkpoint shards."""
    folder = weights_dir / H3_FAMILY_FOLDERS[family] / "transformer"
    # safetensors maps a bare "cuda" to device 0, not the rank's current device.
    device = torch.device("cuda", torch.cuda.current_device())
    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel()
    geometry = dict(model.config)
    for shard in sorted(folder.glob("model-*.safetensors")):
        state = convert_minimax_h3_transformer_checkpoint_to_diffusers(
            load_file(shard, device=str(device)), geometry, qkv_layout="interleaved"
        )
        unexpected = model.load_state_dict(
            state, strict=False, assign=True
        ).unexpected_keys
        if unexpected:
            raise ValueError(
                f"{shard.name} has keys the transformer lacks: {unexpected[:4]}"
            )
    if missing := [name for name, p in model.named_parameters() if p.is_meta]:
        raise ValueError(f"checkpoint is missing transformer weights: {missing[:4]}")
    fp32_modules = tuple(model._keep_in_fp32_modules or ())
    for name, module in model.named_modules():
        dtype = torch.float32 if name.split(".")[0] in fp32_modules else torch.bfloat16
        module.to(device=device, dtype=dtype, non_blocking=True)
    model.requires_grad_(False)
    return model


def target_suffixes(spec: ModelSpec) -> tuple[str, ...]:
    lora = spec.lora_config
    assert lora is not None
    suffixes = (ATTENTION_TARGETS if lora.train_attn else ()) + (
        MLP_TARGETS if lora.train_mlp else ()
    )
    if not suffixes:
        raise ValueError("MiniMax-H3 LoRA needs train_attn or train_mlp")
    return suffixes


def row_widths(model: MiniMaxH3Transformer3DModel) -> dict[str, int]:
    """Trailing sizes of the 2-D inputs; a TensorData built without `shape` arrives flat."""
    config = model.config
    video = config.in_channels * math.prod(config.patch_size)
    audio = config.audio_in_channels
    return {
        "hidden_states": video,
        "video_target": video,
        "audio_hidden_states": audio,
        "audio_target": audio,
        "encoder_hidden_states": config.text_dim,
        "position_ids": 3,
    }


def datum_tensors(
    datum: Datum, widths: Mapping[str, int], device: torch.device
) -> dict[str, torch.Tensor]:
    inputs = datum.loss_fn_inputs
    required = (*BATCHED_INPUTS, *SHARED_INPUTS, "video_target", "audio_target")
    if missing := [key for key in required if key not in inputs]:
        raise ValueError(f"flow_matching datum is missing {missing}")
    tensors = {}
    for key, value in inputs.items():
        tensor = value.to_torch()
        if key in widths:
            tensor = tensor.reshape(-1, widths[key])
        tensors[key] = tensor.to(device, non_blocking=True)
    return tensors


def flow_matching_losses(
    prediction: Mapping[str, torch.Tensor], tensors: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    losses = {}
    for modality, output in MODALITIES:
        error = (
            (prediction[output][0].float() - tensors[f"{modality}_target"].float())
            .pow(2)
            .mean(-1)
        )
        weight = tensors.get(f"{modality}_weight")
        if weight is None:
            losses[modality] = error.mean()
        else:
            losses[modality] = (error * weight).sum() / weight.sum().clamp_min(1.0)
    return losses


class MiniMaxH3LoraBackend(Backend):
    def __init__(
        self,
        config: H3BackendConfig,
        model: MiniMaxH3Transformer3DModel,
        *,
        base_model: str,
    ) -> None:
        self.config = config
        self.base_model = base_model
        self.model = model
        self.device = next(model.parameters()).device
        self.widths = row_widths(model)
        if config.gradient_checkpointing:
            self.model.enable_gradient_checkpointing()
        self.free_slots = [f"slot{i}" for i in reversed(range(config.max_lora_slots))]
        self.adapters: dict[str, AdapterState] = {}
        self._checkpoint_captures: dict[str, dict[str, Any]] = {}
        self._sampler_captures: dict[str, CapturedAdapterSnapshot] = {}
        # Volume commit and reload misbehave while the other lane has files open.
        self._checkpoint_io_lock = threading.Lock()

    def accept_model(self, model_id: str, spec: ModelSpec) -> None:
        if spec.parameterization != "lora" or spec.lora_config is None:
            raise ValueError("MiniMax-H3 backend trains LoRA adapters only")
        if spec.base_model != self.base_model:
            raise ValueError(
                f"base model {spec.base_model!r} does not match {self.base_model!r}"
            )
        if existing := self.adapters.get(model_id):
            if existing.spec != spec:
                raise ValueError(
                    f"model {model_id} already has a different specification"
                )
            return
        target_modules = self._target_modules(spec)
        if not self.free_slots:
            raise RuntimeError(
                f"all {self.config.max_lora_slots} LoRA slots are in use"
            )
        slot = self.free_slots.pop()
        try:
            if spec.lora_config.seed is not None:
                torch.manual_seed(spec.lora_config.seed)
            self.model.add_adapter(
                PeftLoraConfig(
                    r=spec.lora_config.rank,
                    lora_alpha=self.config.lora_alpha,
                    target_modules=target_modules,
                ),
                adapter_name=slot,
            )
            params = list(self._adapter_parameters(slot))
            for param in params:
                param.data = param.data.float()
            optimizer = torch.optim.AdamW(params)
        except BaseException:
            if slot in self.model.peft_config:
                self.model.delete_adapters(slot)
            self.free_slots.append(slot)
            raise
        self.adapters[model_id] = AdapterState(slot, spec, optimizer)

    def forward_backward(
        self, batch: ForwardBatch
    ) -> tuple[ForwardBackwardOutput, ...]:
        if batch.loss_fn != "flow_matching":
            raise ValueError(
                f"MiniMax-H3 backend supports only flow_matching, not {batch.loss_fn!r}"
            )
        return tuple(
            self._run_item(item.model_id, item.data, batch.forward_only)
            for item in batch.items
        )

    def optim_step(
        self, model_ids: tuple[str, ...], adam: AdamParams
    ) -> tuple[OptimStepResponse, ...]:
        if len(set(model_ids)) != len(model_ids):
            raise ValueError("optim_step contains duplicate model ids")
        responses = []
        for model_id in model_ids:
            state = self._adapter(model_id)
            if not state.accumulating:
                raise ValueError(f"model {model_id} has no accumulated gradients")
            params = list(self._adapter_parameters(state.slot))
            max_norm = adam.grad_clip_norm if adam.grad_clip_norm > 0 else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm).item()
            for group in state.optimizer.param_groups:
                group.update(
                    lr=adam.learning_rate,
                    betas=(adam.beta1, adam.beta2),
                    eps=adam.eps,
                    weight_decay=adam.weight_decay,
                )
            state.optimizer.step()
            state.optimizer.zero_grad(set_to_none=True)
            state.accumulating = False
            state.optimizer_step += 1
            responses.append(OptimStepResponse(metrics={"grad_norm:mean": grad_norm}))
        return tuple(responses)

    def capture_checkpoint(
        self,
        model_id: str,
        snapshot_id: str,
        *,
        destination: str,
        include_optimizer: bool,
    ) -> None:
        if snapshot_id in self._checkpoint_captures:
            raise ValueError(f"checkpoint snapshot already exists: {snapshot_id}")
        state = self._adapter(model_id)
        self._checkpoint_captures[snapshot_id] = {
            "destination": destination,
            "path": self.config.checkpoint_dir / destination / model_id,
            "metadata": {
                "schema_version": 1,
                "backend": "minimax_h3",
                "family": self.config.family,
                "base_model": self.base_model,
                "engine_definition_id": os.environ.get("SPINDLE_DEFINITION_ID"),
                "parameterization": {"type": "lora"},
                "lora_config": self._saved_lora_config(state.spec),
                "optimizer_step": state.optimizer_step,
                "has_optimizer": include_optimizer,
            },
            "payload": {
                "adapter": self._adapter_state(state.slot),
                "optimizer": optimizer_state_on_cpu(state.optimizer)
                if include_optimizer
                else None,
            },
        }

    def persist_checkpoint(
        self, snapshot_id: str, destination: str, *, overwrite: bool = False
    ) -> str:
        capture = self._checkpoint_captures.pop(snapshot_id)
        if capture["destination"] != destination:
            raise ValueError("snapshot destination does not match its capture")
        path: Path = capture["path"]
        with self._checkpoint_io_lock:
            if (path / "metadata.json").exists() and not overwrite:
                raise FileExistsError(f"checkpoint already exists: {path}")
            path.mkdir(parents=True, exist_ok=True)
            # metadata.json goes last: readers treat it as the complete marker.
            temporary = path / "checkpoint.pt.tmp"
            torch.save(capture["payload"], temporary)
            os.replace(temporary, path / "checkpoint.pt")
            temporary = path / "metadata.json.tmp"
            temporary.write_text(
                json.dumps(capture["metadata"], sort_keys=True), encoding="utf-8"
            )
            os.replace(temporary, path / "metadata.json")
            checkpoint_volume().commit()
        return str(path)

    def load_checkpoint(
        self, model_id: str, uri: str, *, restore_optimizer: bool = False
    ) -> None:
        state = self._adapter(model_id)
        with self._checkpoint_io_lock:
            checkpoint_volume().reload()
            try:
                metadata = json.loads(
                    (Path(uri) / "metadata.json").read_text(encoding="utf-8")
                )
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid MiniMax-H3 checkpoint: {uri}") from exc
            self._validate_checkpoint(metadata, state.spec, restore_optimizer)
            payload = torch.load(
                Path(uri) / "checkpoint.pt", map_location="cpu", weights_only=True
            )
        set_peft_model_state_dict(
            self.model, payload["adapter"], adapter_name=state.slot
        )
        state.optimizer = torch.optim.AdamW(list(self._adapter_parameters(state.slot)))
        if restore_optimizer:
            state.optimizer.load_state_dict(payload["optimizer"])
        state.optimizer_step = metadata["optimizer_step"] if restore_optimizer else 0
        state.accumulating = False

    def capture_sampler_snapshot(
        self, model_id: str, capture_id: str, requested_version: int
    ) -> SamplerPublication:
        if capture_id in self._sampler_captures:
            raise ValueError(f"sampler snapshot already exists: {capture_id}")
        state = self._adapter(model_id)
        lora = state.spec.lora_config
        assert lora is not None
        self._sampler_captures[capture_id] = CapturedAdapterSnapshot(
            model_id=model_id,
            publish_version=requested_version,
            state={
                name: tensor.to(torch.bfloat16)
                for name, tensor in self._adapter_state(state.slot).items()
            },
            config={
                "base_model_name_or_path": self.base_model,
                "bias": "none",
                "inference_mode": True,
                "lora_alpha": self.config.lora_alpha,
                "lora_dropout": 0.0,
                "peft_type": "LORA",
                "r": lora.rank,
                "target_modules": self._target_modules(state.spec),
            },
            bulletin_root=os.environ["SPINDLE_BULLETIN_ROOT"],
            bulletin_volume=os.environ["SPINDLE_BULLETIN_VOLUME"],
            writer=True,
        )
        return SamplerPublication(
            publish_version=requested_version,
            base_model=self.base_model,
            optimizer_step=state.optimizer_step,
        )

    def publish_sampler_snapshot(self, capture_id: str) -> None:
        try:
            persist_adapter_snapshot(self._sampler_captures[capture_id])
        finally:
            self._sampler_captures.pop(capture_id, None)

    def unload_model(self, model_id: str) -> None:
        state = self.adapters.pop(model_id, None)
        if state is None:
            return
        self.model.delete_adapters(state.slot)
        self.free_slots.append(state.slot)

    def close(self) -> None:
        self.adapters.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _run_item(
        self, model_id: str, data: tuple[Datum, ...], forward_only: bool
    ) -> ForwardBackwardOutput:
        state = self._adapter(model_id)
        self.model.set_adapter(state.slot)
        if not forward_only and not state.accumulating:
            state.optimizer.zero_grad(set_to_none=True)
        outputs = []
        totals = {modality: 0.0 for modality, _ in MODALITIES}
        for datum in data:
            tensors = datum_tensors(datum, self.widths, self.device)
            with (
                torch.set_grad_enabled(not forward_only),
                torch.autocast(self.device.type, dtype=torch.bfloat16),
            ):
                prediction = self.model(
                    **{key: tensors[key].unsqueeze(0) for key in BATCHED_INPUTS},
                    **{key: tensors[key] for key in SHARED_INPUTS},
                )
            losses = flow_matching_losses(prediction, tensors)
            if not forward_only:
                sum(losses.values()).backward()
            outputs.append(
                {
                    f"{name}_loss": TensorData(
                        data=[value.item()], dtype="float32", shape=[1]
                    )
                    for name, value in losses.items()
                }
            )
            for name, value in losses.items():
                totals[name] += value.item()
        if not forward_only:
            state.accumulating = True
        loss = sum(totals.values())
        return ForwardBackwardOutput(
            loss_fn_output_type="MiniMaxH3FlowMatchingLoss",
            loss_fn_outputs=outputs,
            metrics={
                "loss:sum": loss,
                "loss:mean": loss / max(len(data), 1),
                "n_sequences:sum": float(len(data)),
                **{f"{name}_loss:sum": value for name, value in totals.items()},
            },
        )

    def _target_modules(self, spec: ModelSpec) -> list[str]:
        return [
            f"transformer_blocks.{index}.{suffix}"
            for index in range(len(self.model.transformer_blocks))
            for suffix in target_suffixes(spec)
        ]

    def _saved_lora_config(self, spec: ModelSpec) -> dict[str, Any]:
        lora = spec.lora_config
        assert lora is not None
        return {
            "rank": lora.rank,
            "alpha": self.config.lora_alpha,
            "seed": lora.seed,
            "train_attn": lora.train_attn,
            "train_mlp": lora.train_mlp,
            "train_unembed": lora.train_unembed,
        }

    def _validate_checkpoint(
        self, metadata: dict[str, Any], spec: ModelSpec, restore_optimizer: bool
    ) -> None:
        if metadata.get("schema_version") != 1 or metadata.get("backend") != (
            "minimax_h3"
        ):
            raise ValueError("checkpoint was not saved by the MiniMax-H3 backend")
        if (metadata.get("base_model"), metadata.get("family")) != (
            self.base_model,
            self.config.family,
        ):
            raise ValueError(
                f"checkpoint is for {metadata.get('base_model')} "
                f"{metadata.get('family')}, not {self.base_model} {self.config.family}"
            )
        saved = {
            key: value
            for key, value in metadata.get("lora_config", {}).items()
            if key != "seed"
        }
        expected = self._saved_lora_config(spec)
        del expected["seed"]
        if saved != expected:
            raise ValueError(
                f"checkpoint LoRA settings {saved} do not match this model's {expected}"
            )
        if restore_optimizer and not metadata.get("has_optimizer"):
            raise ValueError("checkpoint was saved without optimizer state")

    def _adapter(self, model_id: str) -> AdapterState:
        if model_id not in self.adapters:
            raise KeyError(f"unknown model: {model_id}")
        return self.adapters[model_id]

    def _adapter_parameters(self, slot: str) -> Iterator[torch.nn.Parameter]:
        return (
            param
            for name, param in self.model.named_parameters()
            if f".{slot}." in name
        )

    def _adapter_state(self, slot: str) -> dict[str, torch.Tensor]:
        state = get_peft_model_state_dict(self.model, adapter_name=slot)
        return {name: tensor.detach().cpu().clone() for name, tensor in state.items()}


def checkpoint_volume() -> modal.Volume:
    return modal.Volume.from_name(os.environ["SPINDLE_CHECKPOINT_VOLUME"], version=2)


def optimizer_state_on_cpu(optimizer: torch.optim.Optimizer) -> dict[str, object]:
    state = optimizer.state_dict()
    return {
        "state": {
            index: {
                key: value.detach().cpu().clone()
                if isinstance(value, torch.Tensor)
                else value
                for key, value in tensors.items()
            }
            for index, tensors in state["state"].items()
        },
        "param_groups": copy.deepcopy(state["param_groups"]),
    }


def build_executor() -> DistributedExecutor:
    command_group, checkpoint_group, sampler_group = initialize_distributed_runtime()
    config = H3BackendConfig.from_env()
    base_model = os.environ["SPINDLE_BASE_MODEL"]
    backend = MiniMaxH3LoraBackend(
        config,
        load_transformer(config.hf_checkpoint, config.family),
        base_model=base_model,
    )
    return DistributedExecutor(
        backend,
        command_group=command_group,
        checkpoint_persistence_group=checkpoint_group,
        sampler_persistence_group=sampler_group,
    )
