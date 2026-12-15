import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tinker import AdamParams

from spindle.backends import ModelSpec, miles_fft
from spindle.backends.deployment import backend_config
from spindle.backends.miles_config import parse_backend_config
from spindle.configs.inkling2_mini_fft_64k import config as recipe

MODEL = recipe.model


class FakeRuntime:
    def __init__(self, bulletin: SimpleNamespace) -> None:
        self.bulletin = bulletin
        self.calls = []

    def execute(self, method: str, **kwargs: object) -> list[dict]:
        self.calls.append(method)
        if method == "publish_full_sampler_snapshot":
            self.bulletin.version += 1
        return [{}]

    def optim_step(self, params: dict) -> dict[int, dict]:
        return {0: {"grad_norm": 1.0}}


@pytest.fixture
def backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> miles_fft.MilesFullBackend:
    bulletin = SimpleNamespace(version=0)
    monkeypatch.setattr(
        miles_fft,
        "FFTSnapshotBulletin",
        lambda root: SimpleNamespace(
            read_latest=lambda model_id: SimpleNamespace(version=bulletin.version)
        ),
    )
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(tmp_path / "bulletin"))
    monkeypatch.setenv("SPINDLE_BULLETIN_VOLUME", "bulletin")
    config, _, _ = parse_backend_config(backend_config(recipe))
    backend = miles_fft.MilesFullBackend(
        config,
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model=MODEL,
        runtime=FakeRuntime(bulletin),
    )
    backend.accept_model("m", ModelSpec(base_model=MODEL, parameterization="full"))
    return backend


def captures(backend: miles_fft.MilesFullBackend) -> int:
    return backend.runtime.calls.count("capture_full_sampler_snapshot")


def test_training_during_a_publish_is_published_next_time(
    backend: miles_fft.MilesFullBackend,
) -> None:
    backend.capture_sampler_snapshot("m", "a", 1)
    backend.accumulating = True
    backend.optim_step(("m",), AdamParams(learning_rate=1e-6))
    backend.publish_sampler_snapshot("a")

    backend.capture_sampler_snapshot("m", "b", 2)
    backend.publish_sampler_snapshot("b")
    backend.capture_sampler_snapshot("m", "c", 3)

    assert captures(backend) == 2


def test_weights_only_load_is_refused_before_reaching_the_trainer(
    backend: miles_fft.MilesFullBackend, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "metadata.json").write_text(
        json.dumps(
            {
                "backend": "miles",
                "base_model": MODEL,
                "parameterization": {"type": "full"},
                "has_optimizer": True,
            }
        )
    )
    with pytest.raises(ValueError, match="optimizer state"):
        backend.load_checkpoint("m", str(checkpoint), restore_optimizer=False)
    assert "load_full_checkpoint" not in backend.runtime.calls
