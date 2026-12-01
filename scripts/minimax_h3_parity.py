"""Check the diffusers H3 transformer Spindle trains against DiffSynth's reference model.

    PYTHONPATH=~/ben/research-ops:scripts modal run --detach scripts/minimax_h3_parity.py

Both models load MiniMax's original shards and run one forward pass on the
same packed 1 s clip. A second diffusers load with the wrong fused-QKV row
order is the negative control: it must disagree with the reference.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
import types
from pathlib import Path

import modal
import torch

from minimax_h3_lora_smoke import (
    BASE_MODEL,
    VOLUMES,
    weights_dir,
    base_image,
    clip_datum,
    log,
)

DIFFSYNTH_COMMIT = "974cfa37f27ac55eba3b6d10efa21f876900572d"
DIFFSYNTH_DIT = "/opt/diffsynth/diffsynth/models/minimax_h3_dit.py"

app = modal.App(
    "ro-spindle-minimax-parity",
    image=base_image.run_commands(
        "git clone -q https://github.com/modelscope/DiffSynth-Studio.git /opt/diffsynth",
        f"git -C /opt/diffsynth checkout -q {DIFFSYNTH_COMMIT}",
    ).add_local_python_source("spindle", "rops", "minimax_h3_lora_smoke"),
)


def reference_class() -> type:
    """Import DiffSynth's H3 DiT alone, with its two framework helpers replaced by plain torch."""
    core = types.ModuleType("dsref.core")
    attention = types.ModuleType("dsref.core.attention")
    attention.attention_forward = lambda q, k, v, scale: (
        torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)
    )
    gradient = types.ModuleType("dsref.core.gradient")
    gradient.gradient_checkpoint_forward = lambda block, use, offload, *args, **kwargs: (
        block(*args, **kwargs)
    )
    sys.modules |= {
        "dsref": types.ModuleType("dsref"),
        "dsref.core": core,
        "dsref.core.attention": attention,
        "dsref.core.gradient": gradient,
        "dsref.models": types.ModuleType("dsref.models"),
    }
    spec = importlib.util.spec_from_file_location(
        "dsref.models.minimax_h3_dit", DIFFSYNTH_DIT
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.MiniMaxH3DiT


def load_reference(folder: Path) -> torch.nn.Module:
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    with init_empty_weights(include_buffers=True):
        model = reference_class()()
    for shard in sorted(folder.glob("model-*.safetensors")):
        model.load_state_dict(
            load_file(shard, device="cuda"), strict=False, assign=True
        )
    if missing := [name for name, p in model.named_parameters() if p.is_meta]:
        raise ValueError(f"reference model is missing weights: {missing[:4]}")
    return model.to(device="cuda", dtype=torch.bfloat16).eval()


def compare(
    name: str, output: tuple[torch.Tensor, ...], reference: tuple[torch.Tensor, ...]
) -> dict[str, float]:
    row = {}
    for modality, ours, theirs in zip(
        ("video", "audio"), output, reference, strict=True
    ):
        ours, theirs = ours.float().flatten(), theirs.float().flatten()
        row[f"{modality}_rel_l2"] = round(
            ((ours - theirs).norm() / theirs.norm()).item(), 5
        )
        row[f"{modality}_cosine"] = round(
            torch.nn.functional.cosine_similarity(ours, theirs, dim=0).item(), 6
        )
    print(name, row, flush=True)
    return row


@app.function(gpu="H200", cpu=8, memory=262144, volumes=VOLUMES, timeout=3600)
def parity(commit: str, seconds: int = 1) -> None:
    import os

    from huggingface_hub import snapshot_download

    from spindle.backends import minimax_h3_lora

    os.environ["SMOKE_COMMIT"] = commit
    torch.cuda.set_device(0)
    datum = clip_datum(seconds)
    inputs = {
        key: value.to_torch().cuda() for key, value in datum.loss_fn_inputs.items()
    }
    rows = inputs["token_tags"].shape[0]

    def run_diffusers(qkv_layout: str) -> tuple[torch.Tensor, ...]:
        convert = minimax_h3_lora.convert_minimax_h3_transformer_checkpoint_to_diffusers
        minimax_h3_lora.convert_minimax_h3_transformer_checkpoint_to_diffusers = (
            lambda checkpoint, config, **_: convert(
                checkpoint, config, qkv_layout=qkv_layout
            )
        )
        try:
            model = minimax_h3_lora.load_transformer(weights_dir(), "ref2va")
        finally:
            minimax_h3_lora.convert_minimax_h3_transformer_checkpoint_to_diffusers = (
                convert
            )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(
                **{
                    key: inputs[key].unsqueeze(0)
                    for key in minimax_h3_lora.BATCHED_INPUTS
                },
                **{key: inputs[key] for key in minimax_h3_lora.SHARED_INPUTS},
                return_dict=False,
            )
        del model
        torch.cuda.empty_cache()
        return tuple(tensor[0].cpu() for tensor in output)

    def run_reference() -> tuple[torch.Tensor, ...]:
        folder = (
            Path(snapshot_download(BASE_MODEL, allow_patterns=["Ref2VA/transformer/*"]))
            / "Ref2VA/transformer"
        )
        model = load_reference(folder)
        video_rows, audio_rows = inputs["video_indices"], inputs["audio_indices"]
        x = torch.zeros(1, rows, 96, device="cuda", dtype=torch.bfloat16)
        x[0, video_rows] = inputs["hidden_states"].to(torch.bfloat16)
        audio = torch.zeros(1, rows, 32, device="cuda", dtype=torch.bfloat16)
        audio[0, audio_rows] = inputs["audio_hidden_states"].to(torch.bfloat16)
        text = inputs["encoder_hidden_states"].to(torch.bfloat16)

        def positions(indices: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"position_ids": indices}

        with torch.no_grad():
            output = model(
                x=x,
                audio_x=audio,
                img_position_ids=inputs["position_ids"].unsqueeze(0),
                unique_timesteps=inputs["timestep"],
                inverse_indices=inputs["timestep_indices"],
                update_mask=torch.ones(video_rows.shape[0], device="cuda"),
                token_tags=inputs["token_tags"],
                prompt_embeds=text,
                img_pos_info=positions(video_rows),
                audio_pos_info=positions(audio_rows),
                text_pos_info=positions(inputs["text_indices"]),
                img_pos_for_infer_output_info=positions(video_rows),
                packed_seq_params={
                    "cu_seqlens_q": torch.tensor([0, rows]),
                    "max_seqlen_q": rows,
                },
                refiner_packed_seq_params={
                    "cu_seqlens_q": torch.tensor([0, text.shape[0]]),
                    "max_seqlen_q": text.shape[0],
                },
            )
        del model
        torch.cuda.empty_cache()
        return tuple(tensor.cpu() for tensor in output)

    start = time.perf_counter()
    reference = run_reference()
    common = {
        "model": BASE_MODEL,
        "family": "ref2va",
        "gpu": "H200",
        "clip_s": seconds,
        "rows": rows,
        "diffsynth_commit": DIFFSYNTH_COMMIT[:9],
    }
    for layout in ("interleaved", "stacked"):
        row = compare(layout, run_diffusers(layout), reference)
        log(
            "h3_parity",
            {
                **common,
                "qkv_layout": layout,
                "role": "spindle" if layout == "interleaved" else "negative_control",
                **row,
            },
        )
    print(f"done in {time.perf_counter() - start:.0f}s", flush=True)


@app.local_entrypoint()
def main(seconds: int = 1) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    call = parity.spawn(commit, seconds)
    print(f"spawned parity: {call.object_id}")
