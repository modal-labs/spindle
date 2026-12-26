"""Unit tests for Stitch v0.2.1 multi-LoRA pools, lora_codecs negotiation, and StitchAdapterPublisher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from stitch import ModeConflictError, MultiLoraSync, Run, RunConfig

from spindle.backends.stitch_adapters import (
    CoalescedCommitter,
    StitchAdapterPublisher,
    StitchControlTarget,
)
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.providers.modal import lora_pool, stitch_pool
from spindle.providers.modal.lora_pool import (
    LoraPoolSpec,
    LoraPoolState,
    build_stitch_run_config,
)


def _lora_deployment(preset: str = "qwen35-9b-lora-16k") -> DeploymentConfig:
    return DeploymentConfig.create(load(config_path(preset)))


@pytest.mark.parametrize(
    ("image_name", "image_override", "expected_codecs"),
    [
        ("sglang-stitch-v1.0.1", None, ["safetensors", "bpxz0002"]),
        ("sglang-v0.5.23-6ce41f3", None, ["safetensors"]),
        ("sglang-v0.5.23-c4182b2", None, ["safetensors"]),
        ("", None, ["safetensors"]),
        (
            "sglang-v0.5.23-6ce41f3",
            "radixark/miles:dev-202612232026",
            ["safetensors", "bpxz0002"],
        ),
        (
            "spindle.providers.modal.rollout_image:image_11_stitch_v101",
            None,
            ["safetensors", "bpxz0002"],
        ),
    ],
)
def test_stitch_pool_lora_codecs_auto_selection(
    image_name: str, image_override: str | None, expected_codecs: list[str]
) -> None:
    assert (
        stitch_pool.lora_codecs_for_image(image_name, image_override=image_override)
        == expected_codecs
    )


def test_lora_pool_run_config_advertises_bpxz_only_on_stitch_sglang() -> None:
    legacy = _lora_deployment()
    spec = LoraPoolSpec(legacy.definition_id)
    legacy_cfg = build_stitch_run_config(legacy, spec, image="im-legacy")
    assert RunConfig.from_json(legacy_cfg.to_json()) == legacy_cfg
    assert legacy_cfg.versions is None
    assert legacy_cfg.adapters == spec.adapters_root
    assert legacy_cfg.lora_codecs == ["safetensors"]

    stitch_recipe = load(config_path("qwen35-9b-lora-16k"))
    stitch_recipe.inference_image = "sglang-stitch-v1.0.1"
    stitch_dep = DeploymentConfig.create(stitch_recipe)
    stitch_cfg = build_stitch_run_config(stitch_dep, spec, image="im-stitch")
    assert stitch_cfg.lora_codecs == ["safetensors", "bpxz0002"]


def test_deploy_lora_pool_creates_run_and_starts_adapters_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _lora_deployment()
    spec = LoraPoolSpec(row.definition_id)
    starts: list[tuple[int, str]] = []

    class FakeClient:
        def __init__(self, url: str, **_: object) -> None:
            self.url = url

        def start(
            self, version: int = 0, *, kind: str = "gpu_delta", **_: object
        ) -> dict[str, Any]:
            starts.append((version, kind))
            return {
                "inference_url": "https://lora-engines.modal.run",
                "start_id": "sid-lora",
            }

    monkeypatch.setattr(
        lora_pool,
        "create_run",
        lambda cfg: Run(url="https://lora-control.modal.run", app_name=cfg.app_name),
    )
    monkeypatch.setattr(lora_pool, "StitchClient", FakeClient)

    state = lora_pool.deploy_pool(spec, config=row, image="im-test")
    assert isinstance(state, LoraPoolState)
    assert state.app_name == spec.app_name
    assert state.control_url == "https://lora-control.modal.run"
    assert state.inference_url == "https://lora-engines.modal.run"
    assert state.start_id == "sid-lora"
    assert state.mode == "in_place"
    assert starts == [(-1, "adapters")]


@pytest.mark.parametrize(
    ("advertised_codecs", "expected_codec", "expected_suffix"),
    [
        (["safetensors", "bpxz0002"], "bpxz", ".bpxz"),
        (["safetensors"], "safetensors", ".safetensors"),
    ],
)
def test_stitch_adapter_publisher_negotiates_codec_and_writes_version_json(
    tmp_path: Path,
    advertised_codecs: list[str],
    expected_codec: str,
    expected_suffix: str,
) -> None:
    torch = pytest.importorskip("torch")
    commits: list[bool] = []
    published: list[dict[str, Any]] = []
    info_calls = 0

    def make_sync(
        control_url: str, adapters_dir: Path, **kwargs: object
    ) -> MultiLoraSync:
        sync_kwargs: dict[str, Any] = dict(kwargs)
        sync = MultiLoraSync(
            control_url,
            adapters_dir,
            upload_mode="none",
            codec=sync_kwargs["codec"],
            commit=sync_kwargs["commit"],
            bpxz_min_bytes=0,
            keep=sync_kwargs["keep"],
        )

        def fake_info() -> dict[str, Any]:
            nonlocal info_calls
            info_calls += 1
            return {
                "inference_url": "https://engines",
                "capabilities": {"lora_codecs": advertised_codecs},
            }

        sync.client.info = fake_info  # type: ignore[method-assign]
        sync.client.publish_adapter = lambda **kw: (  # type: ignore[method-assign]
            published.append(kw) or {"synced": 1}
        )
        return sync

    committer = CoalescedCommitter(lambda: commits.append(True))
    publisher = StitchAdapterPublisher(
        tmp_path,
        mode="in_place",
        commit=committer.commit,
        resolve_control=lambda: StitchControlTarget(
            "https://control", "sid-1", "in_place"
        ),
        sync_factory=make_sync,
        codec="auto",
        bpxz_min_bytes=0,
    )
    tensors = {
        "base_model.model.q_proj.lora_A.weight": torch.randn(
            4, 32, dtype=torch.bfloat16
        ),
        "base_model.model.q_proj.lora_B.weight": torch.randn(
            32, 4, dtype=torch.bfloat16
        ),
    }
    res1 = publisher.publish_tensors("model-a", 1, tensors, adapter_config={"r": 4})
    res2 = publisher.publish_tensors("model-a", 2, tensors, adapter_config={"r": 4})

    assert info_calls == 1
    assert len(commits) == 2
    assert len(published) == 2
    assert res1["metrics"]["codec"] == expected_codec
    assert res2["metrics"]["codec"] == expected_codec
    out_dir = tmp_path / res2["path"]
    assert any(p.name.endswith(expected_suffix) for p in out_dir.iterdir())
    assert json.loads((out_dir / "version.json").read_text()) == {
        "adapter": "model-a",
        "version": 2,
    }


def test_stitch_adapter_publisher_retries_409_and_supports_snapshot_and_withdraw(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    targets = iter(
        [
            StitchControlTarget("https://control", "stale-sid", "in_place"),
            StitchControlTarget("https://control", "fresh-sid", "in_place"),
        ]
    )
    calls: list[dict[str, Any]] = []

    def make_sync(
        control_url: str, adapters_dir: Path, **kwargs: object
    ) -> MultiLoraSync:
        sync_kwargs: dict[str, Any] = dict(kwargs)
        sync = MultiLoraSync(
            control_url,
            adapters_dir,
            upload_mode="none",
            codec="safetensors",
            keep=sync_kwargs["keep"],
        )
        sync.client.info = lambda: {  # type: ignore[method-assign]
            "inference_url": "https://engines",
            "capabilities": {"lora_codecs": ["safetensors"]},
        }

        def fake_publish(**kw: object) -> dict[str, Any]:
            calls.append(dict(kw))
            if kw["start_id"] == "stale-sid":
                raise ModeConflictError("stale start", status_code=409)
            return {"synced": 1}

        sync.client.publish_adapter = fake_publish  # type: ignore[method-assign]
        return sync

    publisher = StitchAdapterPublisher(
        tmp_path,
        mode="in_place",
        resolve_control=lambda: next(targets),
        sync_factory=make_sync,
    )
    tensors = {
        "base_model.model.q_proj.lora_A.weight": torch.ones(2, 4, dtype=torch.bfloat16)
    }
    reply = publisher.publish_tensors("model-a", 1, tensors, adapter_config={"r": 2})
    assert reply["lora_name"] == "model-a"
    assert reply["weight_version"] == "1"
    assert [c["start_id"] for c in calls] == ["stale-sid", "fresh-sid"]

    # Snapshot publish sets lora_name=None and weight_version=None.
    snap = publisher.publish_tensors(
        "model-a", 2, tensors, adapter_config={"r": 2}, snapshot=True
    )
    assert snap["lora_name"] is None
    assert snap["weight_version"] is None
    assert snap["mode"] == "snapshot"

    # Withdraw sends withdrawn=True.
    publisher.withdraw("model-a")
    assert calls[-1]["withdrawn"] is True
    assert calls[-1]["lora_name"] == "model-a"
