"""Run the stock-SDK e2e client in ben-dev against the deployed frontend, without its web URL.

    PYTHONPATH=~/ben/research-ops:scripts modal run --detach --env ben-dev scripts/minimax_h3_e2e_modal.py

ben-dev only serves web endpoints behind proxy auth. This container runs the
frontend's control-plane ASGI app on localhost instead, bound to the deployed
frontend's app ID so it shares its Dicts and volumes, and reaches the deployed
frontend's functions (trainer reconciler, weight download, trainer spawn) by
name. Everything after the HTTP hop is the deployed path.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import asdict

import modal

from spindle.providers.modal.deployment_configs import FRONTEND_SETTINGS_ENV
from spindle.providers.modal.image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)

PREFIX = "ro-spindle-minimax"
ENVIRONMENT = "ben-dev"
PORT = 8123

if modal.is_local():
    from minimax_h3_ben_dev import config as recipe
    from spindle.control_plane.deployments import FrontendSettings

    SETTINGS_JSON = json.dumps(asdict(FrontendSettings.from_recipe(recipe)))
else:
    SETTINGS_JSON = os.environ.get(FRONTEND_SETTINGS_ENV, "")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(*CORE_PACKAGES, TINKER_PACKAGE, "numpy", "pillow")
    .pip_install(STITCH_PACKAGE, "huggingface-hub")
    .env({FRONTEND_SETTINGS_ENV: SETTINGS_JSON, "SPINDLE_APP_NAME": PREFIX})
    .add_local_python_source("spindle", ignore=ignore_config_source)
    .add_local_python_source("rops", "minimax_h3_lora_smoke", "minimax_h3_e2e")
)
app = modal.App(f"{PREFIX}-e2e", image=image)


@app.function(
    cpu=4,
    memory=32768,
    timeout=2 * 3600,
    volumes={
        "/checkpoints": modal.Volume.from_name(f"{PREFIX}-checkpoints", version=2),
        "/bulletin": modal.Volume.from_name(f"{PREFIX}-bulletin", version=2),
        "/usage": modal.Volume.from_name(f"{PREFIX}-usage", version=2),
        "/rops": modal.Volume.from_name("research-ops", version=2),
    },
    secrets=[modal.Secret.from_name(f"{PREFIX}-api")],
)
def e2e(frontend_app_id: str, commit: str, video: str) -> None:
    import uvicorn

    import minimax_h3_e2e
    from spindle.providers.modal import app as frontend
    from spindle.providers.modal import kv

    os.environ |= {
        "SPINDLE_FRONTEND_APP_ID": frontend_app_id,
        "SMOKE_COMMIT": commit,
    }
    for name, value in list(vars(frontend).items()):
        if isinstance(value, modal.Function):
            setattr(
                frontend,
                name,
                modal.Function.from_name(PREFIX, name, environment_name=ENVIRONMENT),
            )
    frontend.current_app_id = kv.current_app_id = lambda: frontend_app_id
    # The same app the frontend's `server` function builds.
    asgi = frontend.create_control_plane_app(
        frontend._plane(),
        frontend.DEPLOYMENTS,
        api_key=os.environ["TINKER_API_KEY"],
        checkpoint_volume=frontend.CHECKPOINT_VOLUME_NAME,
        apps_status=frontend._apps_status,
        deploy_apps=frontend._start_app_deploy,
        stop_apps=frontend._stop_apps,
        usage_sink=frontend.usage_sink(frontend.APP_NAME),
        openai_sample=frontend.execute_openai.remote_gen.aio,
    )
    server = uvicorn.Server(
        uvicorn.Config(asgi, host="127.0.0.1", port=PORT, log_level="warning")
    )
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    try:
        minimax_h3_e2e.main(f"http://127.0.0.1:{PORT}", root="/rops", size=video)
    finally:
        modal.Volume.from_name("research-ops", version=2).commit()
        server.should_exit = True


@app.local_entrypoint()
def main(video: str = "preview") -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    frontend_app_id = modal.App.lookup(PREFIX, environment_name=ENVIRONMENT).app_id
    e2e.remote(frontend_app_id, commit, video)
