"""SGLang plugin that adds Spindle's LoRA server to the samplers Stitch runs.

Stitch starts SGLang from its command line, so Spindle joins the HTTP server through
SGLang's plugin entry points. Running this module installs the entry point.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import multiprocessing
import os
import sysconfig
import threading
from argparse import ArgumentParser, Namespace
from inspect import signature
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from spindle.providers.modal.usage import upload_sink
from spindle.startup_timing import SAMPLER_COMPONENT, timeline
from spindle.usage import ContainerUsage, UsageMeter, poll_busy

from .lora_server import LoraMiddleware
from .serving import LORA_PLUGIN, server_arguments, sglang_busy

PLUGIN_GROUP = "sglang.srt.plugins"
ADAPTERS_ENV = "SPINDLE_ADAPTERS_ROOT"
FRONTEND_ENV = "SPINDLE_FRONTEND"
POOL_APP_ENV = "SPINDLE_POOL_APP"
BASE_MODEL_ENV = "SPINDLE_BASE_MODEL"
OPTIONS_ENV = "SPINDLE_SGLANG_OPTIONS"
# Only the plugin defines this flag, so SGLang exits at startup when the plugin did
# not load. It would otherwise serve base weights.
REQUIRED_FLAG = "--spindle-lora-server"
SERVER_URL = "http://127.0.0.1:8000"

logger = logging.getLogger(__name__)


def activate() -> None:
    # SGLang loads plugins in its scheduler processes too.
    if multiprocessing.parent_process() is not None:
        return
    try:
        # Only sampler images contain SGLang.
        from sglang.srt.entrypoints.http_server import app
        from sglang.srt.server_args import ServerArgs

        _add_lora_server(
            app,
            ServerArgs,
            options=json.loads(os.environ[OPTIONS_ENV]),
            adapters=Path(os.environ[ADAPTERS_ENV]),
        )
    except Exception as error:
        # SGLang only logs plugin errors, and would then serve base weights.
        raise SystemExit(f"Spindle's LoRA server failed to load: {error!r}") from error
    timeline(SAMPLER_COMPONENT, pool=os.environ.get(POOL_APP_ENV)).mark("plugin_loaded")
    threading.Thread(
        target=_report_startup, name="spindle-startup", daemon=True
    ).start()


def _add_lora_server(
    app: FastAPI, server_args: type, *, options: dict[str, Any], adapters: Path
) -> None:
    """Apply the recipe's options and add the LoRA server once SGLang parses its flags.

    Some options have no flag for every value, and flags differ between SGLang images.
    """
    arguments = server_arguments(options, signature(server_args).parameters)
    if unknown := arguments.keys() - signature(server_args).parameters.keys():
        raise ValueError(f"this SGLang has no options {sorted(unknown)}")
    add_cli_args = server_args.add_cli_args
    from_cli_args = server_args.from_cli_args

    def with_required_flag(parser: ArgumentParser) -> None:
        add_cli_args(parser)
        parser.add_argument(REQUIRED_FLAG, action="store_true")

    def with_options(args: Namespace) -> object:
        vars(args).update(arguments)
        app.add_middleware(
            LoraMiddleware,
            host=app,
            adapters=adapters,
            tokenizer=not options.get("skip_tokenizer_init"),
            admin_key=args.admin_api_key,
        )
        return from_cli_args(args)

    server_args.add_cli_args = staticmethod(with_required_flag)
    server_args.from_cli_args = with_options


def _report_startup(stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    startup = timeline(SAMPLER_COMPONENT)
    while not _is_healthy():
        if stop.wait(2):
            return
    startup.mark("sglang_healthy")
    busy = sglang_busy(8000)
    try:
        busy()
    except Exception:  # noqa: BLE001 - usage must not stop sampling
        # Without busy time, the pool's cost is split by tokens alone.
        logger.exception("Can't read SGLang metrics; not recording pool idle time")
        return
    usage = ContainerUsage(
        UsageMeter(upload_sink(os.environ[FRONTEND_ENV])).start(),
        app_name=os.environ[POOL_APP_ENV],
        base_model=os.environ[BASE_MODEL_ENV],
        started_at=startup.origin,
    )
    poll_busy(usage, busy)


def _is_healthy() -> bool:
    try:
        return httpx.get(f"{SERVER_URL}/health", trust_env=False).is_success
    except httpx.HTTPError:
        return False


def install(site_packages: Path, source_root: Path) -> None:
    """Make `spindle` importable from any directory and register the plugin."""
    (site_packages / "spindle-source.pth").write_text(f"{source_root}\n")
    metadata = site_packages / "spindle_sglang_plugin-1.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: spindle-sglang-plugin\nVersion: 1\n"
    )
    (metadata / "entry_points.txt").write_text(
        f"[{PLUGIN_GROUP}]\n{LORA_PLUGIN} = spindle.inference.sglang_plugin:activate\n"
    )


def check_launcher(launcher: Path) -> None:
    """Fail the image build if this SGLang would serve without the plugin."""
    if "load_plugins()" not in launcher.read_text():
        raise SystemExit(f"{launcher} does not load SGLang plugins")


if __name__ == "__main__":
    install(Path(sysconfig.get_path("purelib")), Path(__file__).parents[2])
    package = importlib.util.find_spec("sglang")
    if package is None or package.origin is None:
        raise SystemExit("SGLang is not installed")
    check_launcher(Path(package.origin).with_name("launch_server.py"))
