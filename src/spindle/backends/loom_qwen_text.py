"""Load flat Qwen3.5 text checkpoints with the checkpoint's vocabulary."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from loom.models.qwen3_5.loader import load_weights
from loom.models.qwen3_5.model import Qwen3_5
from safetensors import safe_open
from transformers import Qwen3_5TextConfig

try:
    from loom.models.qwen3_5.model import Decoder as _Decoder
except ImportError:
    _Decoder = None

if _Decoder is not None:

    class _TextModel(Qwen3_5):
        def __init__(self, decoder: object) -> None:
            super().__init__(decoder)  # type: ignore[arg-type]
            # Keep the flat model.layers.* names for both checkpoint loading and PEFT export.
            self.model = decoder  # type: ignore[assignment]

        @property
        def backbone(self) -> object:
            return self.model
else:

    class _TextModel(Qwen3_5):  # type: ignore[no-redef]
        def _init_backbone(self, backbone: object) -> None:
            super()._init_backbone(backbone)  # type: ignore[arg-type]
            # Keep the flat model.layers.* names for both checkpoint loading and PEFT export.
            self.model = backbone  # type: ignore[assignment]

        @property
        def backbone(self) -> object:
            return self.model


def build_qwen_text(directory: Path, device: torch.device, context: int) -> Qwen3_5:
    raw = json.loads((directory / "config.json").read_text())
    if raw.get("model_type") != "qwen3_5_text":
        raise ValueError(
            "Custom Loom checkpoints must have model_type='qwen3_5_text', "
            f"got {raw.get('model_type')!r}"
        )
    config = Qwen3_5TextConfig.from_dict(raw)
    if config.max_position_embeddings < context:
        raise ValueError(
            "max_context_length exceeds the checkpoint's max_position_embeddings"
        )
    with torch.device("meta"):
        if _Decoder is not None and hasattr(_TextModel, "dense"):
            model = _TextModel.dense(config).bfloat16()
        else:
            model = _TextModel(config).bfloat16()
    if (directory / "model.safetensors.index.json").is_file():
        load_weights(model, directory, device)
    else:
        # Loom expects a shard index even for a single safetensors file.
        weights = directory / "model.safetensors"
        with safe_open(weights, framework="pt", device="cpu") as reader:
            index = dict.fromkeys(reader.keys(), weights.name)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / weights.name).symlink_to(weights.absolute())
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": index})
            )
            load_weights(model, root, device)
    return model.requires_grad_(False)
