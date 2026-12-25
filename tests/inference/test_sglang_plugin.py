"""The plugin that adds Spindle's LoRA server to an SGLang started by Stitch."""

import json
import sys
from argparse import ArgumentParser, Namespace
from importlib.metadata import distributions
from inspect import signature
from pathlib import Path
from types import ModuleType

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from spindle.inference import sglang_plugin


class ServerArgs:
    def __init__(
        self,
        model_path: str,
        context_length: int = 0,
        enable_multimodal: bool | None = None,
        tp_size: int = 1,
        dp_size: int = 1,
        enable_dp_attention: bool = False,
        admin_api_key: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.context_length = context_length
        self.enable_multimodal = enable_multimodal
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.enable_dp_attention = enable_dp_attention

    @staticmethod
    def add_cli_args(parser: ArgumentParser) -> None:
        parser.add_argument("--model-path")
        parser.add_argument("--admin-api-key")

    @classmethod
    def from_cli_args(cls, args: Namespace) -> "ServerArgs":
        names = signature(cls).parameters.keys() & vars(args).keys()
        return cls(**{name: getattr(args, name) for name in names})


@pytest.fixture
def sglang(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FastAPI, type]:
    app = FastAPI()
    server_args = type("ServerArgs", (ServerArgs,), {})
    modules = {
        "sglang": {"__path__": []},
        "sglang.srt": {"__path__": []},
        "sglang.srt.entrypoints": {"__path__": []},
        "sglang.srt.entrypoints.http_server": {"app": app},
        "sglang.srt.server_args": {"ServerArgs": server_args},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sglang_plugin, "_report_startup", lambda: None)
    monkeypatch.setenv(sglang_plugin.ADAPTERS_ENV, str(tmp_path))
    return app, server_args


def test_plugin_applies_the_recipe_and_adds_the_lora_server(
    sglang: tuple[FastAPI, type], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, server_args = sglang
    options = {
        "context_length": 64,
        # SGLang has no flag that turns multimodal off.
        "enable_multimodal": False,
        "tp_size": 2,
        # This release predates the option.
        "attn_dp_size": 2,
    }
    monkeypatch.setenv(sglang_plugin.OPTIONS_ENV, json.dumps(options))
    sglang_plugin.activate()
    parsed = server_args.from_cli_args(
        Namespace(
            model_path="/assets/model",
            context_length=8,
            enable_multimodal=None,
            admin_api_key="key",
        )
    )
    assert vars(parsed) == {
        "model_path": "/assets/model",
        "context_length": 64,
        "enable_multimodal": False,
        "tp_size": 2,
        "dp_size": 2,
        "enable_dp_attention": True,
    }
    with TestClient(app) as client:
        assert client.get("/routing-state").json()["active"] == 0


@pytest.mark.parametrize("options", ['{"tp_size": 1, "unknown_option": 1}', "not json"])
def test_sglang_does_not_serve_base_weights_when_the_plugin_fails(
    sglang: tuple[FastAPI, type], monkeypatch: pytest.MonkeyPatch, options: str
) -> None:
    monkeypatch.setenv(sglang_plugin.OPTIONS_ENV, options)
    # SGLang logs an Exception from a plugin and continues.
    with pytest.raises(SystemExit, match="LoRA server failed to load"):
        sglang_plugin.activate()


def test_installed_plugin_is_discoverable(tmp_path: Path) -> None:
    sglang_plugin.install(tmp_path, Path("/root"))
    sglang_plugin.install(tmp_path, Path("/root"))
    assert (tmp_path / "spindle-source.pth").read_text() == "/root\n"
    [entry] = [
        entry
        for distribution in distributions(path=[str(tmp_path)])
        for entry in distribution.entry_points
    ]
    assert entry.group == "sglang.srt.plugins"
    assert entry.load() is sglang_plugin.activate


@pytest.mark.parametrize("loads", [True, False])
def test_image_build_fails_if_sglang_does_not_load_plugins(
    tmp_path: Path, loads: bool
) -> None:
    launcher = tmp_path / "launch_server.py"
    launcher.write_text("load_plugins()\n" if loads else "run_server()\n")
    if loads:
        sglang_plugin.check_launcher(launcher)
    else:
        with pytest.raises(SystemExit, match="does not load SGLang plugins"):
            sglang_plugin.check_launcher(launcher)
