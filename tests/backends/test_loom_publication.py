import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from spindle.backends.loom_publication import (
    _install_checkpoint,
    _prepare_sampler_files,
    _refresh_checkpoint,
)
from spindle.providers.modal.checkpoint_storage import RETIRING_PREFIX


def test_failed_overwrite_preserves_last_checkpoint(tmp_path: Path) -> None:
    target = tmp_path / "step/model"
    target.mkdir(parents=True)
    (target / "weights").write_text("original")
    source = tmp_path / "capture"
    source.mkdir()
    (source / "weights").write_text("updated")
    backup = target.with_name(RETIRING_PREFIX + target.name)
    volume = Mock()
    volume.commit.side_effect = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        _install_checkpoint(source, target, backup, overwrite=True, volume=volume)
    assert (target / "weights").read_text() == "original"

    target.rename(backup)
    _refresh_checkpoint(tmp_path, target, None)
    assert (target / "weights").read_text() == "original"


def test_inkling_sampler_rewrites_only_the_selected_targets(tmp_path: Path) -> None:
    path = tmp_path / "adapter_config.json"
    path.write_text(json.dumps({"r": 32, "target_modules": ["gate_attn", "unembed"]}))
    _prepare_sampler_files(tmp_path, "thinkingmachines/Inkling-2-Small")
    assert json.loads(path.read_text()) == {
        "r": 32,
        "target_modules": ["model.llm.layers.*.attn.gate_attn", "lm_head"],
    }
