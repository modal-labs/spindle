"""Operator CLI for Python deployments. Only `deploy` provisions Modal resources; `stop` releases them."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import Future
from functools import partial
from importlib import resources
from pathlib import Path

import httpx
import modal
from rich.console import Console
from stitch import stop_run

from spindle import deploy_wizard
from spindle.config_validation import runs_on_gb200
from spindle.configuration import BaseConfig
from spindle.deployments import (
    DeploymentConfig,
    config_path,
    load,
    validate_frontend,
)
from spindle.providers.modal.deployment_apps import (
    build_inference_app,
    build_rollout_app,
    build_sampler_image,
    build_trainer_app,
)
from spindle.control_plane.deployments import FRONTEND_FIELDS, FrontendSettings
from spindle.providers.modal.deployment_configs import (
    FRONTEND_SETTINGS_ENV,
    PLATFORM_ENV,
    WORKER_CONFIG_ENV,
    WORKER_ROLE_ENV,
    delete_registry,
    deployed_configs,
    deployed_platform,
    deployed_pools,
    frontend_app_id,
    start_weights_download,
    write_registry,
)
from spindle.providers.modal.fft_pool import FFTPoolSpec
from spindle.providers.modal.lora_pool import LoraPoolSpec
from spindle.providers.modal.lora_pool import deploy_pool as deploy_lora_pool
from spindle.usage import attribute_cost, row_from, usage_window
from spindle.version import __version__, deployment_tag, source_commit


RECIPE_FIELDS = frozenset(key for key in vars(BaseConfig) if not key.startswith("_"))
ADD_POLL_S = 10
ADD_TIMEOUT_S = 60 * 60
OVERHEAD_LINES = ("idle", "cold_start", "unattributed")
NO_CONFIGS = (
    "No configs given. Run `spindle deploy` in a terminal to pick models interactively, "
    "pass config files or bundled config names (e.g. `spindle deploy qwen35-9b-lora-16k`), "
    "or pass --all to deploy the standard bundled configs."
)


def compile_configs(paths):
    recipes = [load(path) for path in paths]
    return [DeploymentConfig.create(recipe) for recipe in recipes]


def config_file(arg):
    """A config file path, or the name of a bundled config."""
    if arg.endswith(".py"):
        return Path(arg)
    path = config_path(arg)
    if not path.is_file():
        raise ValueError(
            f"unknown config {arg!r}; run `spindle deploy` to pick from the bundled models"
        )
    return path


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def app_is_missing(app_name, environment):
    try:
        modal.App.lookup(app_name, environment_name=environment)
    except modal.exception.NotFoundError:
        return True
    return False


def apps_to_publish(configs, current_configs, environment, trainers, inference):
    """Add names whose apps are missing or whose trainer/inference settings changed."""
    current_by_name = {deployment.name: deployment for deployment in current_configs}
    for deployment in configs:
        current = current_by_name.get(deployment.name)
        if app_is_missing(deployment.trainer_app_name, environment) or (
            current is not None
            and deployment.trainer_identity() != current.trainer_identity()
        ):
            trainers.add(deployment.name)
        if (
            app_is_missing(deployment.inference_app_name, environment)
            # Without a registry row, the app may predate sampler affinity or Stitch pools.
            or (
                current is None
                and (deployment.sampler_handles_affinity or deployment.stitch_lora_pool)
            )
            or (
                current is not None
                and deployment.inference_identity() != current.inference_identity()
            )
        ):
            inference.add(deployment.name)
    return trainers, inference


def deploy(configs, *, refresh_trainers=(), refresh_inference=(), run_steps=None):
    """Deploy missing or changed trainer and inference apps, then the frontend.

    The listed configs are added to or updated in the frontend's registry;
    recipes it already serves and that are not listed keep serving.
    """
    if sys.version_info[:2] not in ((3, 12), (3, 13)):
        raise ValueError("Python deployment requires Python 3.12 or 3.13")
    trainers = set(refresh_trainers)
    inference = set(refresh_inference)
    names = {deployment.name for deployment in configs}
    unknown = (trainers | inference) - names
    if unknown:
        raise ValueError(f"unknown configs to refresh: {sorted(unknown)}")
    validate_frontend([deployment.recipe for deployment in configs])
    for deployment in configs:
        deployment.check_app_names()
    for deployment in configs:
        if deployment.inference_settings.get("enable_metrics") is False:
            print(
                f"Warning: {deployment.name} turns off SGLang metrics, so its "
                "sampler pools don't record idle time and their whole cost is "
                "split by tokens.",
                file=sys.stderr,
            )
    platform = configs[0].recipe.platform
    environment = platform["modal"]["environment"]
    served = deployed_configs(platform["frontend"], environment)
    current_configs = [DeploymentConfig.from_registry(row) for row in served]
    unlisted = [row for row in served if row["recipe"]["name"] not in names]
    current_platform = deployed_platform(platform["frontend"], environment)
    if current_platform is not None and current_platform != platform:
        if unlisted:
            raise ValueError(
                "This deploy changes the frontend's platform settings, so "
                "recipes it does not list would keep apps built for the old "
                f"settings: {sorted(row['recipe']['name'] for row in unlisted)}. "
                "List them in this deploy too."
            )
        trainers.update(names)
        inference.update(names)
    current_refresh = {
        current.name: current.trainer_refresh for current in current_configs
    }
    configs = [
        deployment.model_copy(
            update={
                "trainer_refresh": uuid.uuid4().hex[:12]
                if deployment.name in trainers
                else current_refresh.get(deployment.name)
            }
        )
        for deployment in configs
    ]
    # The frontend's idle timeouts and sweep interval come from the listed recipes,
    # so they must match the recipes this deploy leaves serving.
    changed = {
        field: sorted(
            current.name
            for current in current_configs
            if current.name not in names
            and getattr(current.recipe, field) != getattr(configs[0].recipe, field)
        )
        for field in FRONTEND_FIELDS
    }
    if any(changed.values()):
        raise ValueError(
            "This deploy changes frontend-wide settings that recipes it does not "
            "list rely on: "
            + "; ".join(
                f"{field} for {recipes}"
                for field, recipes in changed.items()
                if recipes
            )
            + ". Match their settings or list them in this deploy too."
        )
    trainers, inference = apps_to_publish(
        configs, current_configs, environment, trainers, inference
    )
    pools = deployed_pools(platform["frontend"], environment) if inference else []

    def deploy_trainer(deployment):
        if runs_on_gb200(deployment.recipe.trainer_gpu):
            command = [
                sys.executable,
                "-m",
                "modal",
                "deploy",
                "--tag",
                deployment_tag(),
            ]
            if environment:
                command += ["--env", environment]
            command += ["-m", "spindle.providers.modal.deployment_worker_app"]
            env = {
                **os.environ,
                PLATFORM_ENV: json.dumps(platform),
                WORKER_CONFIG_ENV: deployment.model_dump_json(),
                WORKER_ROLE_ENV: "trainer",
                "MODAL_FUNCTION_RUNTIME": "runc",
            }
            env.pop(FRONTEND_SETTINGS_ENV, None)
            captured = {"capture_output": True, "text": True} if run_steps else {}
            subprocess.run(command, env=env, check=True, **captured)
            return
        build_trainer_app(deployment, platform)[0].deploy(
            environment_name=environment, tag=deployment_tag()
        )

    def deploy_inference(deployment):
        build_inference_app(deployment, platform)[0].deploy(
            environment_name=environment, tag=deployment_tag()
        )
        if deployment.parameterization == "lora":
            pool = LoraPoolSpec.of(deployment, platform["frontend"])
            if not app_is_missing(pool.app_name, environment):
                deploy_lora_pool(
                    pool, deployment, platform, capture_output=bool(run_steps)
                )
            return
        known = [
            FFTPoolSpec.from_dict(record)
            for record in pools
            if record["definition_id"] == deployment.definition_id
        ]
        if deployment.sampler_handles_affinity:
            # A stopped frontend lists no pools, yet its base pool may still run.
            base = FFTPoolSpec.base(deployment.definition_id, platform["frontend"])
            if base.app_name not in {pool.app_name for pool in known}:
                known.append(base)
        for pool in known:
            # Pools named for another frontend (from a release before --app
            # named them) are never routed to again; leave them to be stopped.
            if pool.frontend == platform["frontend"] and not app_is_missing(
                pool.app_name, environment
            ):
                build_rollout_app(deployment, pool, platform)[0].deploy(
                    environment_name=environment, tag=deployment_tag()
                )

    def register():
        # An older frontend serves recipes without a registry; carry them over.
        return write_registry(
            platform["frontend"],
            environment,
            [deployment.model_dump(mode="json") for deployment in configs],
            keep_existing=unlisted,
        )

    def deploy_frontend():
        # Fill the registry before the swap when the frontend already exists,
        # so nothing it serves drops out; a new frontend gets it afterwards.
        registered = register()
        command = [sys.executable, "-m", "modal", "deploy", "--tag", deployment_tag()]
        if environment:
            command += ["--env", environment]
        captured = {"capture_output": True, "text": True} if run_steps else {}
        settings = FrontendSettings.from_recipe(configs[0].recipe)
        subprocess.run(
            [*command, "-m", "spindle.providers.modal.app"],
            check=True,
            env={
                **os.environ,
                FRONTEND_SETTINGS_ENV: json.dumps(asdict(settings)),
                "SPINDLE_APP_NAME": platform["frontend"],
            },
            **captured,
        )
        if not registered:
            register()

    def start_weights(deployment):
        try:
            downloading = start_weights_download(
                platform["frontend"], environment, deployment.definition_id
            )
        except Exception as exc:
            return f"not started ({exc}); the first request starts the download"
        if downloading is None:
            return "not started; the first request starts the download"
        return "downloading in the background" if downloading else "ready"

    steps = []
    for deployment in configs:
        if deployment.name in trainers:
            steps.append(
                (f"Trainer    {deployment.name}", partial(deploy_trainer, deployment))
            )
        if deployment.name in inference:
            steps.append(
                (f"Inference  {deployment.name}", partial(deploy_inference, deployment))
            )
    steps.append(("API server", deploy_frontend))
    for deployment in configs:
        steps.append(
            (f"Weights    {deployment.name}", partial(start_weights, deployment))
        )
    build_image = partial(
        build_sampler_image,
        platform["frontend"],
        environment,
        tuple(deployment.recipe.inference_image for deployment in configs),
    )
    if run_steps is not None:
        run_steps(steps, [("Sampler image", in_background(build_image))])
        return
    with modal.enable_output():
        building = in_background(build_image)
        for label, step in steps:
            note = step()
            if note:
                print(f"{' '.join(label.split())}: {note}")
        try:
            building.result()
        except Exception as exc:
            print(
                f"Sampler image build failed: {exc}\n"
                "The first sampling request builds it instead.",
                file=sys.stderr,
            )


def app_prefixes(frontend: str) -> list[str]:
    # Stop order: the frontend and inference apps create pools, so they go before
    # the pools; trainers only use them.
    return [
        f"{frontend}-inference-",
        f"{frontend}-fft-",
        f"{frontend}-lora-",
        f"stitch-{frontend}-lora-",
        f"{frontend}-trainer-",
    ]


def deployment_apps(frontend, environment):
    """Running apps of one deployment, in the order to stop them."""
    command = [sys.executable, "-m", "modal", "app", "list", "--json"]
    if environment:
        command += ["--env", environment]
    environment_vars = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}
    for key in ("FORCE_COLOR", "CLICOLOR_FORCE"):
        environment_vars.pop(key, None)
    rows = json.loads(
        subprocess.run(
            command, check=True, capture_output=True, text=True, env=environment_vars
        ).stdout
    )
    prefixes = app_prefixes(frontend)

    def rank(name):
        if name == frontend:
            return 0
        return next((i for i, p in enumerate(prefixes, 1) if name.startswith(p)), None)

    names = {
        row["description"] or ""
        for row in rows
        if not str(row["state"]).startswith("stop")
    }
    return sorted(
        (name for name in names if rank(name) is not None),
        key=lambda name: (rank(name), name),
    )


def _already_stopped(output):
    return "App is already stopped." in output or "No App with name" in output


def stop(frontend, environment):
    """Stop every app of the deployment, ending its runs."""
    names = deployment_apps(frontend, environment)
    # Looked up even when the frontend is already stopping, so its folder is deleted.
    app_id = frontend_app_id(frontend, environment)
    if not names:
        print(f"No running apps for {frontend}.")
    for name in names:
        if name.startswith(f"stitch-{frontend}-lora-"):
            # Also clears the run state, so a later deploy starts without its adapters.
            stop_run(name.removeprefix("stitch-"), environment=environment)
            print(f"Stopped {name}")
            continue
        command = [sys.executable, "-m", "modal", "app", "stop", "-y", name]
        if environment:
            command += ["--env", environment]
        result = subprocess.run(command, capture_output=True, text=True)
        output = (result.stdout + result.stderr).strip()
        if result.returncode and not _already_stopped(output):
            raise ValueError(f"stopping {name} failed: {output}")
        print(f"Stopped {name}")
    if app_id is not None:
        delete_registry(app_id, environment)
        print(f"Deleted the registry for {frontend} ({app_id})")


def in_background(step):
    """Run `step` on a daemon thread so a failed or interrupted deploy exits promptly."""
    future = Future()

    def run():
        try:
            future.set_result(step())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return future


def _frontend_client():
    base_url = os.environ.get("TINKER_BASE_URL")
    api_key = os.environ.get("TINKER_API_KEY")
    if not base_url or not api_key:
        raise ValueError(
            "Set TINKER_BASE_URL and TINKER_API_KEY to the Spindle frontend's URL and API key."
        )
    headers = {"X-API-Key": api_key}
    if os.environ.get("MODAL_PROXY_TOKEN_ID"):
        headers["Modal-Key"] = os.environ["MODAL_PROXY_TOKEN_ID"]
        headers["Modal-Secret"] = os.environ.get("MODAL_PROXY_TOKEN_SECRET", "")
    return httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=60)


def _response_body(response, action):
    if response.status_code == 405:
        raise ValueError(
            "This frontend predates the deployments API; redeploy it once with spindle deploy."
        )
    if response.is_error:
        try:
            message = response.json()["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text
        raise ValueError(f"{action} failed ({response.status_code}): {message}")
    return response.json()


def add_deployment(
    name, *, base, overrides, poll_s=ADD_POLL_S, timeout_s=ADD_TIMEOUT_S
):
    """Register one config through the frontend's API and wait until its apps are ready."""
    path = "/api/v1/spindle/deployments"
    deadline = time.monotonic() + timeout_s
    with _frontend_client() as client:
        body = {"name": name, "base": base, "overrides": overrides}
        _response_body(client.post(path, json=body), f"Adding {name}")
        print(f"Registered {name}; the frontend is deploying its apps.")
        while True:
            listed = _response_body(client.get(path), "Listing deployments")
            row = next((d for d in listed["deployments"] if d["name"] == name), None)
            if row is None:
                raise ValueError(f"{name} is no longer registered")
            if "apps" not in row:
                raise ValueError(
                    "This frontend does not deploy apps; redeploy it once with spindle deploy."
                )
            if row["apps"] == "ready":
                break
            if row["apps"] == "missing":
                # No deploy is running (one never started); posting again starts it.
                _response_body(client.post(path, json=body), f"Adding {name}")
            if row["apps"] == "failed":
                raise ValueError(
                    f"Deploying {name}'s apps failed: {row.get('apps_error')}. "
                    "Run the same spindle add again to retry."
                )
            if time.monotonic() > deadline:
                raise ValueError(f"{name}'s apps were not ready after {timeout_s}s.")
            time.sleep(poll_s)
    print(f"Added {name}. Train on it by passing base_model={name!r}.")


def remove_deployment(name, *, force=False, confirm=None):
    """Remove one config from a running frontend, warning first if models train on it."""
    path = f"/api/v1/spindle/deployments/{name}"
    with _frontend_client() as client:
        response = client.delete(path)
        if response.status_code == 409:
            print(f"Warning: removing {name} ends training for these models:")
            for model in response.json().get("models", []):
                print(f"  {model['model_id']} (session {model['session_id']})")
            if not force and (confirm is None or not confirm(f"Remove {name} anyway?")):
                raise ValueError(
                    f"Kept {name}. Rerun with --force to remove it anyway."
                )
            response = client.delete(path, params={"force": "true"})
        _response_body(response, f"Removing {name}")
    print(f"Removed {name} and stopped its apps.")


def parse_fields(tokens):
    """`--FIELD=VALUE` / `--FIELD VALUE` tokens into recipe overrides."""
    overrides = {}
    tokens = iter(tokens)
    for token in tokens:
        field, separator, value = token.removeprefix("--").partition("=")
        if not token.startswith("--") or not field:
            raise ValueError(f"expected a --FIELD=VALUE recipe field, got {token!r}")
        if field.split(".", 1)[0] not in RECIPE_FIELDS:
            raise ValueError(f"unknown recipe field: {field}")
        if field == "name":
            raise ValueError("pass the config name as the first argument, not --name")
        if field in overrides:
            raise ValueError(f"duplicate field: {field}")
        if not separator:
            value = next(tokens, None)
            if value is None or value.startswith("--"):
                raise ValueError(f"missing value for --{field}")
        try:
            overrides[field] = json.loads(value)
        except ValueError:
            overrides[field] = value
    return overrides


class PrintVersion(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(
            option_strings,
            dest,
            nargs=0,
            help="show the Spindle version and source commit, then exit",
        )

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"spindle {__version__} ({source_commit() or 'unknown commit'})")
        parser.exit()


def label_keys(value: str) -> tuple[str, ...]:
    keys = tuple(key.strip() for key in value.split(","))
    if not all(keys):
        raise argparse.ArgumentTypeError(
            f"expected comma-separated label keys, got {value!r}"
        )
    return keys


def parser():
    result = argparse.ArgumentParser(prog="spindle", allow_abbrev=False)
    result.add_argument("--version", action=PrintVersion)
    commands = result.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config").add_subparsers(dest="action", required=True)
    init = config.add_parser("init")
    init.add_argument("--preset", required=True)
    validate = config.add_parser("validate")
    validate.add_argument("files", nargs="+")
    apply = commands.add_parser(
        "deploy",
        help="Add or update Python configs behind one frontend",
    )
    apply.add_argument(
        "files",
        nargs="*",
        help="Python config files or bundled config names (none: pick interactively)",
    )
    apply.add_argument(
        "--all",
        action="store_true",
        help="Deploy bundled configs except opt-in Loom recipes",
    )
    apply.add_argument("--app")
    apply.add_argument("--env")
    apply.add_argument("--region")
    apply.add_argument(
        "--refresh-trainer", action="append", default=[], metavar="CONFIG_NAME"
    )
    apply.add_argument(
        "--refresh-inference", action="append", default=[], metavar="CONFIG_NAME"
    )
    add = commands.add_parser(
        "add",
        help="Add a config to a running frontend: spindle add NAME --base BASE --FIELD=VALUE ...",
        allow_abbrev=False,
    )
    add.add_argument("name")
    add.add_argument("--base", required=True, help="Deployed config to start from")
    remove = commands.add_parser(
        "remove", help="Remove a config from a running frontend"
    )
    remove.add_argument("name")
    remove.add_argument(
        "--force",
        action="store_true",
        help="Remove it even if models still train on it, without asking",
    )
    halt = commands.add_parser(
        "stop", help="Stop a deployment's frontend, trainers, and sampler pools"
    )
    halt.add_argument("--app")
    halt.add_argument("--env")
    management = commands.add_parser("deployment").add_subparsers(
        dest="action", required=True
    )
    retry = management.add_parser("retry")
    retry.add_argument("--frontend", required=True)
    retry.add_argument("--env")
    retry.add_argument("definition_id")
    usage = commands.add_parser(
        "usage",
        help="Split Modal cost for a window across runs or teams by tokens processed",
    )
    usage.add_argument(
        "--frontend", required=True, help="Frontend app name, such as spindle"
    )
    usage.add_argument(
        "--since", required=True, help="Window start, e.g. 2026-11-01T00:00:00Z"
    )
    usage.add_argument(
        "--until", required=True, help="Window end, e.g. 2026-11-08T00:00:00Z"
    )
    usage.add_argument(
        "--costs",
        type=Path,
        help="JSON object of Modal app name to USD for the window; by default, read from Modal's billing report",
    )
    usage.add_argument("--env", help="Modal environment the apps run in")
    usage.add_argument(
        "--group-by",
        type=label_keys,
        default=("run_id",),
        help="Comma-separated label keys to group sessions by, such as team_id or team_id,run_id",
    )
    usage.add_argument("--format", choices=("table", "csv"), default="table")
    usage.add_argument(
        "--hide-overhead",
        action="store_true",
        help="Hide idle, cold_start and unattributed cost, which no run is charged for",
    )
    skills = commands.add_parser(
        "skills", help="Manage the bundled agent skills"
    ).add_subparsers(dest="action", required=True)
    install = skills.add_parser(
        "install", help="Install the bundled skills into a project"
    )
    install.add_argument(
        "--project-dir",
        type=Path,
        help="Project root (default: nearest Git repository)",
    )
    install.add_argument(
        "--force",
        action="store_true",
        help="Replace existing skills and Claude links",
    )
    return result


def billed_app_costs(
    report: Iterable, environment: str, frontends: set[str]
) -> tuple[dict[str, float], datetime | None]:
    """Each app's billed cost, and when the last hour billed for any of them ends.

    An app has one row per deploy and hour.
    """
    costs: dict[str, float] = defaultdict(float)
    billed_until = None
    for item in report:
        name = item.description
        created = any(
            name == frontend or name.startswith(tuple(app_prefixes(frontend)))
            for frontend in frontends
        )
        if created and item.environment_name == environment:
            costs[name] += float(item.cost)
            hour_end = item.interval_start + timedelta(hours=1)
            billed_until = max(billed_until or hour_end, hour_end)
    return dict(costs), billed_until


def print_usage_costs(args) -> None:
    """Print each group's share of the window's Modal cost, for example:

    team_id              USD
    t-ads               0.41
    t-ranking           0.22
    ------------------------
    idle                0.53
    cold_start          0.33
    unattributed        0.05
    total               1.54
    """
    start, end = usage_window(args.since, args.until)
    if end > datetime.now(UTC):
        # Cost isn't known for an hour that hasn't ended, so the split would be wrong.
        raise SystemExit("--until must not be in the future.")
    environment = args.env or os.environ.get("MODAL_ENVIRONMENT")
    try:
        read_usage = modal.Function.from_name(
            args.frontend, "usage_rows", environment_name=environment
        )
        usage = read_usage.remote(args.since, args.until)
    except modal.exception.NotFoundError as exc:
        raise SystemExit(
            f"Couldn't find {args.frontend}'s usage_rows function ({exc}). Deploy "
            f"{args.frontend} with this version of Spindle, and check --env."
        ) from exc
    rows = [row_from(row) for row in usage["rows"]]
    if args.costs is not None:
        app_costs = {
            str(app): float(usd)
            for app, usd in json.loads(args.costs.read_text()).items()
        }
    else:
        if not environment:
            raise SystemExit("Pass --env, or --costs with each app's cost.")
        try:
            report = modal.Workspace.from_context().billing.report(
                start=start, end=end, resolution="h"
            )
        except Exception as exc:
            raise SystemExit(
                f"Couldn't read Modal's billing report: {exc}\n"
                "Pass --costs with each app's cost instead."
            ) from exc
        app_costs, billed_until = billed_app_costs(report, environment, {args.frontend})
        if billed_until is None:
            raise SystemExit(
                f"Modal's billing report has no costs for {args.frontend} in this "
                "window yet; it can lag a few hours. Try an earlier --until, or pass "
                "--costs."
            )
        if billed_until < end:
            # Cost for later hours isn't billed yet, so their tokens would take a share of it.
            print(
                f"Modal's billing report covers this window only until "
                f"{billed_until:%Y-%m-%dT%H:%M}Z; splitting usage before then.",
                file=sys.stderr,
            )
            rows = [row for row in rows if row.timestamp < billed_until.timestamp()]
    if uncosted := sorted({row.app_name for row in rows} - app_costs.keys()):
        print(
            f"No cost for {', '.join(uncosted)}; its usage isn't counted.",
            file=sys.stderr,
        )
    costs = attribute_cost(
        rows, app_costs, sessions=usage["sessions"], group_by=args.group_by
    )
    blank = ("",) * (len(args.group_by) - 1)
    reserved = (*OVERHEAD_LINES, "total")
    groups = [
        (
            tuple(
                f"{value} ({key})" if value in reserved else value
                for value, key in zip(group, args.group_by)
            ),
            usd,
        )
        for group, usd in costs.items()
        if isinstance(group, tuple)
    ]
    groups.sort(key=lambda item: -item[1])
    overhead = [
        ((name, *blank), costs[name])
        for name in OVERHEAD_LINES
        if name in costs and not args.hide_overhead
    ]
    if args.format == "csv":
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow((*args.group_by, "usd"))
        for group, usd in groups + overhead:
            writer.writerow((*group, f"{usd:.2f}"))
        return
    total = ("total", *blank)
    widths = [
        max(map(len, column))
        for column in zip(
            args.group_by, total, *(group for group, _ in groups + overhead)
        )
    ]

    def line(labels: Iterable[str], usd: str) -> str:
        cells = (f"{label:<{width}}" for label, width in zip(labels, widths))
        return "  ".join((*cells, f"{usd:>10}"))

    print(line(args.group_by, "USD"))
    for group, usd in groups:
        print(line(group, f"{usd:.2f}"))
    if overhead:
        print("-" * len(line(args.group_by, "USD")))
    for group, usd in overhead:
        print(line(group, f"{usd:.2f}"))
    print(line(total, f"{sum(usd for _, usd in groups + overhead):.2f}"))


def install_skills(project_dir: Path | None, force: bool) -> None:
    if project_dir is None:
        cwd = Path.cwd().resolve()
        project_dir = next(
            (p for p in (cwd, *cwd.parents) if (p / ".git").exists()), None
        )
        if project_dir is None:
            raise ValueError("Run inside a Git repository or pass --project-dir.")
    skills_dir = Path(resources.files("spindle") / "skills")  # ty: ignore[invalid-argument-type]
    for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
        source = skill_md.parent
        destination = project_dir / ".agents" / "skills" / source.name
        if destination.exists() and not force:
            print(
                f"Skipped {source.name}: {destination} exists; "
                "use --force to replace it.",
                file=sys.stderr,
            )
            continue
        shutil.rmtree(destination, ignore_errors=True)
        shutil.copytree(source, destination)
        link = project_dir / ".claude" / "skills" / source.name
        if link.is_symlink() or not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.unlink(missing_ok=True)
            link.symlink_to(os.path.relpath(destination, link.parent))
        print(f"Installed {source.name} at {destination}")


def main(argv=None):
    cli = parser()
    args, fields = cli.parse_known_args(argv)
    if fields and args.command != "add":
        cli.error(f"unrecognized arguments: {' '.join(fields)}")
    try:
        if args.command == "add":
            add_deployment(args.name, base=args.base, overrides=parse_fields(fields))
        elif args.command == "remove":
            remove_deployment(
                args.name,
                force=args.force,
                confirm=(
                    (
                        lambda question: (
                            input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}
                        )
                    )
                    if interactive()
                    else None
                ),
            )
        elif args.command == "usage":
            print_usage_costs(args)
        elif args.command == "config":
            if args.action == "init":
                module = config_path(args.preset).stem
                if not config_path(args.preset).is_file():
                    raise ValueError(f"unknown example config: {args.preset}")
                print(
                    f'from spindle.configs.{module} import Config as Parent\n\n\nclass Config(Parent):\n    name = "my-model"\n\n\nconfig = Config()'
                )
            else:
                recipes = [load(path) for path in args.files]
                validate_frontend(recipes)
                print(
                    f"Validated {len(recipes)} deployment(s). Backend integration settings are checked when preparing trainers and pools; native options are checked at engine startup."
                )
        elif args.command == "deploy":
            console = Console()
            frontend = args.app or BaseConfig.platform["frontend"]
            environment = args.env or os.environ.get("MODAL_ENVIRONMENT")
            chosen = []
            if args.files:
                paths = [config_file(arg) for arg in args.files]
            elif args.all:
                paths = deploy_wizard.bundled_config_paths()
            elif interactive():
                chosen = deploy_wizard.choose(console, frontend, environment)  # ty: ignore[invalid-argument-type]
                paths = [preset.path for preset in chosen]
            else:
                raise ValueError(NO_CONFIGS)
            configs = compile_configs(paths)
            if args.all and not args.files:
                configs = [d for d in configs if d.recipe.backend != "loom"]
            for deployment in configs:
                platform = deployment.recipe.platform
                if args.app is not None:
                    platform["frontend"] = args.app
                if args.env is not None:
                    platform["modal"]["environment"] = args.env
                if args.region is not None:
                    platform["modal"]["region"] = args.region
            deploy(
                configs,
                refresh_trainers=args.refresh_trainer,
                refresh_inference=args.refresh_inference,
                run_steps=partial(
                    deploy_wizard.deploy_with_progress,
                    console,
                    retry_command=deploy_wizard.deploy_command(chosen),
                )
                if chosen
                else None,
            )
            if chosen:
                deploy_wizard.show_next_steps(console, chosen, frontend, environment)  # ty: ignore[invalid-argument-type]
        elif args.command == "stop":
            stop(
                args.app or BaseConfig.platform["frontend"],
                args.env or os.environ.get("MODAL_ENVIRONMENT"),
            )
        elif args.command == "skills":
            install_skills(args.project_dir, args.force)
        else:
            modal.Function.from_name(
                args.frontend, "clear_deployment_failure", environment_name=args.env
            ).remote(args.definition_id)
    except deploy_wizard.Cancelled:
        cli.exit(1, "Deploy cancelled.\n")
    except deploy_wizard.SetupIncomplete:
        cli.exit(1, "\nRun `spindle deploy` again once the secrets exist.\n")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        cli.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
