import asyncio
import importlib
import runpy
from pathlib import Path
from unittest.mock import patch, sentinel

import modal

from spindle.backends.deployment import backend_config
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.providers.modal.app import PLATFORM
from spindle.providers.modal.checkpoint_storage import (
    CHECKPOINT_ROOT,
    _scan_checkpoints,
)
from spindle.providers.modal.deployment_apps import volumes_for

FULL_DEFINITIONS = (DeploymentConfig.create(load(config_path("qwen35-9b-fft-64k"))),)


def test_checkpoint_storage_creates_one_v2_volume_without_live_lookup() -> None:
    storage_path = Path(__file__).parents[2] / (
        "src/spindle/providers/modal/checkpoint_storage.py"
    )
    with patch.object(
        modal.Volume,
        "from_name",
        return_value=sentinel.checkpoint_volume,
    ) as from_name:
        storage = runpy.run_path(str(storage_path))

    from_name.assert_called_once_with(
        "spindle-checkpoints",
        create_if_missing=True,
        version=2,
    )
    assert storage["CHECKPOINT_ROOT"] == "/checkpoints"


def test_deployments_use_configured_checkpoint_storage():
    for definition in FULL_DEFINITIONS:
        with patch.object(
            modal.Volume, "from_name", side_effect=lambda name, **kwargs: (name, kwargs)
        ):
            volumes = volumes_for(PLATFORM)
        assert volumes[CHECKPOINT_ROOT] == (
            PLATFORM["storage"]["checkpoints"],
            {"create_if_missing": True, "version": 2},
        )
        assert volumes["/bulletin"][0] == PLATFORM["storage"]["bulletin"]
        assert backend_config(definition.recipe)["checkpoint_dir"] == CHECKPOINT_ROOT


def test_same_checkpoint_name_isolated_by_model(tmp_path, monkeypatch) -> None:
    app = importlib.import_module("spindle.providers.modal.app")

    def scan(model_id):
        return _scan_checkpoints(str(tmp_path), model_id)

    monkeypatch.setattr(app, "CHECKPOINT_ROOT", str(tmp_path))
    for relative in ("final/run-a", "final/run-b"):
        checkpoint = tmp_path / relative
        checkpoint.mkdir(parents=True)
        (checkpoint / "metadata.json").write_text("{}")
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("notes")
    entries = scan(None)
    assert {(e["model_id"], e["name"]) for e in entries} == {
        ("run-a", "final"),
        ("run-b", "final"),
    }
    assert len(entries) == 2
    assert scan("run-a")[0]["path"] == str(tmp_path / "final/run-a")
    assert scan("missing") == []
    with (
        patch.object(app.checkpoint_volume, "reload"),
        patch.object(app.checkpoint_volume, "commit"),
    ):
        asyncio.run(app._delete_checkpoint(str(tmp_path / "final/run-a")))
    assert scan("run-a") == []
    assert len(scan("run-b")) == 1


def test_scan_checkpoints_hides_internal_entries_but_keeps_user_dot_names(
    tmp_path: Path,
) -> None:
    for relative in (
        ".baseline/tenant-a",
        ".spindle-staging.notes/tenant-a",
        "step-1/tenant-a",
        "step-1/.spindle-staging.tenant-a.snap1",
        "step-1/.spindle-retiring.tenant-a.snap0",
        ".spindle-captures/tenant-a",
    ):
        directory = tmp_path / relative
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text("{}")

    entries = _scan_checkpoints(str(tmp_path), None)
    assert {(entry["name"], entry["model_id"]) for entry in entries} == {
        (".baseline", "tenant-a"),
        (".spindle-staging.notes", "tenant-a"),
        ("step-1", "tenant-a"),
    }
    assert {
        (entry["name"], entry["model_id"])
        for entry in _scan_checkpoints(str(tmp_path), "tenant-a")
    } == {
        (".baseline", "tenant-a"),
        (".spindle-staging.notes", "tenant-a"),
        ("step-1", "tenant-a"),
    }
