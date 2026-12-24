"""The SGLang worker receives its resolved constructor options without argparse."""

import json
import runpy
import sys
from types import ModuleType

import pytest

from spindle.deployments import DeploymentConfig, config_path, load


def _run_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
    row: DeploymentConfig,
    server_args: type,
    calls: list,
) -> None:
    modules = {
        "sglang": {"__path__": []},
        "sglang.srt": {"__path__": []},
        "sglang.launch_server": {"run_server": lambda args: calls.append("run")},
        "sglang.srt.plugins": {"load_plugins": lambda: calls.append("plugins")},
        "sglang.srt.server_args": {"ServerArgs": server_args},
        "sglang.srt.utils": {"kill_process_tree": lambda *a, **k: calls.append("stop")},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        sys, "argv", ["sglang", row.asset_path, json.dumps(row.inference_settings)]
    )
    runpy.run_module("spindle.inference.sglang", run_name="__main__")


@pytest.mark.parametrize("admin_key", [None, "internal-test-key"])
def test_sglang_constructor_receives_recorded_settings(
    monkeypatch: pytest.MonkeyPatch, admin_key: str | None
) -> None:
    if admin_key:
        monkeypatch.setenv("SPINDLE_SGLANG_ADMIN_KEY", admin_key)
    else:
        monkeypatch.delenv("SPINDLE_SGLANG_ADMIN_KEY", raising=False)
    row = DeploymentConfig.create(load(config_path("qwen35-9b-lora-16k")))
    calls = []

    class ServerArgs:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)
            self.log_level = "info"

    _run_entrypoint(monkeypatch, row, ServerArgs, calls)
    assert calls == [
        "plugins",
        {
            "model_path": row.asset_path,
            "host": "127.0.0.1",
            "port": 8001,
            **row.inference_settings,
            **({"admin_api_key": admin_key} if admin_key else {}),
        },
        "run",
        "stop",
    ]


@pytest.mark.parametrize(
    "name, has_marker, marked",
    [
        ("ergo-lora-256k", True, True),
        # An SGLang without the marker rejects it as an unknown argument.
        ("ergo-lora-256k", False, False),
        # A model that sets no backend keeps SGLang's own choice.
        ("qwen35-9b-lora-16k", True, False),
    ],
)
def test_only_a_configured_expert_backend_is_marked_as_chosen(
    monkeypatch: pytest.MonkeyPatch, name: str, has_marker: bool, marked: bool
) -> None:
    monkeypatch.delenv("SPINDLE_SGLANG_ADMIN_KEY", raising=False)
    row = DeploymentConfig.create(load(config_path(name)))
    calls = []

    class ServerArgs:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)
            self.log_level = "info"

    class MarkedServerArgs(ServerArgs):
        def __init__(
            self, _moe_a2a_backend_explicitly_set: bool = False, **kwargs: object
        ) -> None:
            super().__init__(
                _moe_a2a_backend_explicitly_set=_moe_a2a_backend_explicitly_set,
                **kwargs,
            )

    _run_entrypoint(
        monkeypatch, row, MarkedServerArgs if has_marker else ServerArgs, calls
    )
    assert calls[1].get("_moe_a2a_backend_explicitly_set", False) is marked


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"attn_dp_size": 4}, {"dp_size": 4, "enable_dp_attention": True}),
        ({"attn_dp_size": 1, "dp_size": 2}, {"dp_size": 2}),
    ],
)
def test_attention_width_on_older_sglang(
    monkeypatch: pytest.MonkeyPatch, options: dict, expected: dict
) -> None:
    spec = load(config_path("qwen35-4b-fft-64k"))
    spec.inference_gpus_per_node = 4
    spec.sglang_cfg = options
    calls = []

    class ServerArgs:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)
            self.log_level = "info"

    _run_entrypoint(monkeypatch, DeploymentConfig.create(spec), ServerArgs, calls)
    assert "attn_dp_size" not in calls[1]
    assert calls[1]["dp_size"] == expected["dp_size"]
    assert calls[1].get("enable_dp_attention") == expected.get("enable_dp_attention")
