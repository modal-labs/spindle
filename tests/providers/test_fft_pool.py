"""Focused unit tests for Spindle FFT pools and publication on Stitch v0.2.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file
from stitch import ModeConflictError, Run, RunConfig

from spindle.backends import fft_publication
from spindle.backends.fft_publication import StitchFFTControlTarget
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.inference.fft_bulletin import FFTSnapshotBulletin, VersionRef
from spindle.providers.modal import fft_pool, stitch_pool
from spindle.providers.modal.fft_pool import (
    FFTPoolSpec,
    FFTPoolState,
    build_stitch_run_config,
)


def _fft_deployment(preset: str = "qwen35-4b-fft-64k") -> DeploymentConfig:
    return DeploymentConfig.create(load(config_path(preset)))


def test_pool_spec_round_trips_and_fits_modal_app_name_limit() -> None:
    spec = FFTPoolSpec(
        "definition", "model", True, 0, min_containers=2, max_containers=8
    )
    assert FFTPoolSpec.from_dict({**spec.as_dict(), "touched_at": 1.0}) == spec
    assert spec.app_name == f"stitch-{spec.run_id}"
    assert spec.versions_root == "/bulletin/full/model"
    assert FFTPoolSpec.base("definition", "my-spindle").app_name.startswith(
        "stitch-my-spindle-fft-"
    )
    env = spec.env()
    assert env["SPINDLE_FFT_POOL_APP_NAME"] == spec.app_name
    assert env["SPINDLE_FFT_POOL_LATEST"] == "1"
    assert env["SPINDLE_FFT_POOL_MIN_CONTAINERS"] == "2"

    recipe = "qwen35-35b-a3b-fft-64k"
    pools = [
        FFTPoolSpec(recipe, "a" * 32, True, 0),
        FFTPoolSpec(recipe, "a" * 32, False, 1000000),
        FFTPoolSpec(recipe, "b" * 32, True, 0),
        FFTPoolSpec.base(recipe),
        FFTPoolSpec.base(recipe + "-other"),
    ]
    assert all(len(pool.app_name) < 64 for pool in pools)
    assert len({pool.app_name for pool in pools}) == len(pools)


def test_fft_run_config_roundtrip_and_sizing() -> None:
    row = _fft_deployment()
    spec = FFTPoolSpec(
        row.definition_id,
        "model-a",
        True,
        0,
        min_containers=2,
        max_containers=6,
        scaledown_window=180,
    )
    cfg = build_stitch_run_config(row, spec, image="im-test")
    assert RunConfig.from_json(cfg.to_json()) == cfg
    assert cfg.app_name == spec.app_name
    assert cfg.checkpoint == row.asset_path
    assert cfg.versions == "/bulletin/full/model-a"
    assert cfg.adapters is None
    assert cfg.mount_of(cfg.checkpoint) != cfg.mount_of(cfg.versions)
    assert cfg.pool.min_containers == 2
    assert cfg.pool.max_containers == 6
    assert cfg.pool.scaledown_window == 180
    assert cfg.pool.autoscale is False
    assert "--weight-update-staging" not in cfg.engine.server_args
    assert "--weight-version" not in cfg.engine.server_args


@pytest.mark.parametrize(
    ("latest", "version", "expected_start"),
    [(False, 0, -1), (True, 0, -1), (False, 5, 5)],
)
def test_deploy_fft_pool_creates_run_and_starts_control(
    monkeypatch: pytest.MonkeyPatch,
    latest: bool,
    version: int,
    expected_start: int,
) -> None:
    row = _fft_deployment()
    spec = (
        FFTPoolSpec.base(row.definition_id)
        if not latest and version == 0
        else FFTPoolSpec(row.definition_id, "model-a", latest, version)
    )
    starts: list[tuple[int, dict[str, Any] | None]] = []

    class FakeClient:
        def __init__(self, url: str, **_: object) -> None:
            self.url = url

        def start(
            self,
            version: int = 0,
            *,
            publication: dict[str, Any] | None = None,
            **_: object,
        ) -> dict[str, Any]:
            starts.append((version, publication))
            return {
                "inference_url": "https://fft-engines.modal.run",
                "start_id": "sid-fft",
            }

    monkeypatch.setattr(
        fft_pool,
        "create_run",
        lambda cfg: Run(url="https://fft-control.modal.run", app_name=cfg.app_name),
    )
    monkeypatch.setattr(fft_pool, "StitchClient", FakeClient)

    state = fft_pool.deploy_pool(spec, config=row, image="im-test")
    assert isinstance(state, FFTPoolState)
    assert state.app_name == spec.app_name
    assert state.control_url == "https://fft-control.modal.run"
    assert state.inference_url == "https://fft-engines.modal.run"
    assert state.start_id == "sid-fft"
    assert state.start_version == expected_start
    assert starts[0][0] == expected_start
    if expected_start > 0:
        assert starts[0][1] is not None and starts[0][1]["version"] == expected_start
    else:
        assert starts[0][1] is None


def test_stop_fft_pool_delegates_to_stitch_stop_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool, str | None]] = []
    monkeypatch.setenv("MODAL_ENVIRONMENT", "test-env")
    monkeypatch.setattr(
        stitch_pool,
        "stop_run",
        lambda run_id, *, clear_state=True, environment=None: calls.append(
            (run_id, clear_state, environment)
        ),
    )
    spec = FFTPoolSpec("definition", "model", True, 0)
    fft_pool.stop_pool(spec)
    assert calls == [(spec.run_id, True, "test-env")]


def test_fft_publication_notifies_stitch_control_and_retries_409(
    tmp_path: Path,
) -> None:
    commits: list[bool] = []
    board = FFTSnapshotBulletin(
        tmp_path / "bulletin", commit=lambda: commits.append(True)
    )
    ref = VersionRef("model-a", 1)
    staging = board.staging_dir(ref)
    staging.mkdir(parents=True)
    shard = staging / "delta-00001.safetensors"
    save_file({"model.weight": np.array([1], dtype=np.uint8)}, shard)
    (staging / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"base_version": 0, "delta_encoding": "overwrite"},
                "weight_map": {"model.weight": shard.name},
            }
        ),
        encoding="utf-8",
    )

    targets = iter(
        [
            StitchFFTControlTarget("https://fft-control.modal.run", "stale-sid", -1),
            StitchFFTControlTarget("https://fft-control.modal.run", "fresh-sid", -1),
        ]
    )
    calls: list[dict[str, Any]] = []

    class FakeClient:
        def publish_version(
            self,
            version: int,
            *,
            start: int,
            start_id: str,
            publication: dict[str, Any] | None = None,
            base_version: int | None = None,
        ) -> dict[str, Any]:
            calls.append(
                {
                    "version": version,
                    "start": start,
                    "start_id": start_id,
                    "base_version": base_version,
                    "publication": publication,
                }
            )
            if start_id == "stale-sid":
                raise ModeConflictError("stale start", status_code=409)
            return {"version": version, "engines": {}}

    reply = fft_publication.publish_staged(
        board,
        ref=ref,
        metadata={"optimizer_step": 1, "base_version": 0},
        resolve_control=lambda _: next(targets),
        client_factory=lambda _: FakeClient(),  # type: ignore[arg-type, return-value]
    )
    assert reply == {"version": 1, "engines": {}}
    assert commits == [True, True]
    assert [c["start_id"] for c in calls] == ["stale-sid", "fresh-sid"]
    assert calls[1]["base_version"] == -1
    assert calls[1]["publication"]["version"] == 1
    assert (
        calls[1]["publication"]["manifest"]
        == "updates/model-a-v1/model.safetensors.index.json"
    )
