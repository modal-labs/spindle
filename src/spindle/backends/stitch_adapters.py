"""Direct trainer-side multi-LoRA publication into Stitch's Volume v2 layout and Control API."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import modal
from stitch import ModeConflictError, StitchClient

from spindle.deployments import LORA_SYNC_MODES

REQUIRED_PEFT_FILES = ("adapter_model.safetensors", "adapter_config.json")
DEFAULT_IN_PLACE_KEEP = 2


@dataclass(frozen=True)
class StitchControlTarget:
    """Resolved Stitch Control coordinates for one multi-LoRA pool."""

    control_url: str
    start_id: str
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in LORA_SYNC_MODES:
            raise ValueError(
                f"invalid Stitch adapter mode {self.mode!r}; expected one of {LORA_SYNC_MODES}"
            )
        if not self.control_url:
            raise ValueError("control_url must be non-empty")
        if not self.start_id:
            raise ValueError("start_id must be non-empty")


def _validate_adapter_id(model_id: str) -> None:
    if not model_id or Path(model_id).name != model_id or model_id in {".", ".."}:
        raise ValueError(f"invalid LoRA adapter model_id: {model_id!r}")


def _validate_version(version: int) -> None:
    if isinstance(version, bool) or not isinstance(version, int) or version <= 0:
        raise ValueError(f"invalid LoRA adapter version: {version!r}")


class StitchAdapterPublisher:
    """Writes PEFT weights directly into Stitch's Volume v2 layout and notifies Control."""

    def __init__(
        self,
        adapters_root: str | Path,
        *,
        mode: str,
        commit: Callable[[], None] | None = None,
        resolve_control: Callable[[], StitchControlTarget | None] | None = None,
        client_factory: Callable[[str], StitchClient] | None = None,
        timeout: float = 300.0,
        in_place_keep: int = DEFAULT_IN_PLACE_KEEP,
    ) -> None:
        if mode not in LORA_SYNC_MODES:
            raise ValueError(
                f"invalid Stitch adapter sync mode {mode!r}; expected one of {LORA_SYNC_MODES}"
            )
        self.adapters_root = Path(adapters_root)
        self.mode = mode
        self._commit = commit
        self._resolve_control = resolve_control
        self._client_factory = client_factory or (
            lambda url: StitchClient(url, timeout=timeout)
        )
        self._in_place_keep = max(1, int(in_place_keep))
        self._lock = threading.Lock()
        self._cached_target: StitchControlTarget | None = None

    def sampler_weights_dir(self, model_id: str) -> Path:
        _validate_adapter_id(model_id)
        return self.adapters_root / model_id / "sampler_weights"

    def staging_dir(self, model_id: str, capture_id: str) -> Path:
        sw = self.sampler_weights_dir(model_id)
        sw.mkdir(parents=True, exist_ok=True)
        return sw / f".staging-{capture_id}"

    def publish(
        self,
        model_id: str,
        version: int,
        staging_dir: Path,
        *,
        capture_id: str,
    ) -> dict[str, Any]:
        _validate_adapter_id(model_id)
        _validate_version(version)
        for filename in REQUIRED_PEFT_FILES:
            if not (staging_dir / filename).is_file():
                raise FileNotFoundError(
                    f"missing {filename} in staged adapter {staging_dir}"
                )

        (staging_dir / "version.json").write_text(
            json.dumps(
                {"version": version, "adapter": model_id},
                sort_keys=True,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        sw = self.sampler_weights_dir(model_id)
        if self.mode == "in_place":
            rel_path = self._promote_in_place(
                sw, model_id, version, staging_dir, capture_id
            )
        else:
            rel_path = self._promote_snapshot(sw, model_id, version, staging_dir)

        if self._commit is not None:
            self._commit()

        return self._notify_control(rel_path, withdrawn=False)

    def _promote_in_place(
        self,
        sw: Path,
        model_id: str,
        version: int,
        staging_dir: Path,
        capture_id: str,
    ) -> str:
        target_dir = sw / f".v{version:06d}-{capture_id}"
        if target_dir.exists():
            shutil.rmtree(target_dir)
        os.replace(staging_dir, target_dir)

        tmp_link = sw / f".link-{capture_id}"
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        tmp_link.symlink_to(target_dir.name)
        os.replace(tmp_link, sw / "latest")

        self._prune_old_in_place_dirs(sw, keep_name=target_dir.name)
        return f"{model_id}/sampler_weights/latest"

    def _prune_old_in_place_dirs(self, sw: Path, *, keep_name: str) -> None:
        candidates = sorted(
            (
                entry
                for entry in sw.iterdir()
                if entry.is_dir()
                and not entry.is_symlink()
                and entry.name.startswith(".v")
            ),
            key=lambda entry: entry.name,
        )
        excess = len(candidates) - self._in_place_keep
        if excess <= 0:
            return
        for stale in candidates[:excess]:
            if stale.name != keep_name:
                shutil.rmtree(stale, ignore_errors=True)

    def _promote_snapshot(
        self,
        sw: Path,
        model_id: str,
        version: int,
        staging_dir: Path,
    ) -> str:
        target_dir = sw / str(version)
        if target_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        else:
            try:
                os.rename(staging_dir, target_dir)
            except OSError:
                if not target_dir.exists():
                    raise
                shutil.rmtree(staging_dir, ignore_errors=True)
        return f"{model_id}/sampler_weights/{version}"

    def _get_target(self, *, refresh: bool = False) -> StitchControlTarget | None:
        if self._resolve_control is None:
            return None
        with self._lock:
            if not refresh and self._cached_target is not None:
                return self._cached_target
        target = self._resolve_control()
        if target is not None and target.mode != self.mode:
            raise ValueError(
                f"Stitch pool mode {target.mode!r} does not match trainer mode {self.mode!r}; "
                "mixed adapter modes on a single pool are not supported"
            )
        with self._lock:
            self._cached_target = target
        return target

    def _notify_control(self, rel_path: str, *, withdrawn: bool) -> dict[str, Any]:
        target = self._get_target(refresh=False)
        if target is None:
            return {"path": rel_path, "mode": self.mode, "withdrawn": withdrawn}
        for attempt in range(2):
            client = self._client_factory(target.control_url)
            try:
                reply = client.publish_adapter(
                    rel_path,
                    mode=self.mode,
                    start=-1,
                    start_id=target.start_id,
                    withdrawn=withdrawn,
                )
            except ModeConflictError:
                if attempt == 0:
                    refreshed = self._get_target(refresh=True)
                    if refreshed is not None and refreshed != target:
                        target = refreshed
                        continue
                raise
            return reply if isinstance(reply, dict) else {"path": rel_path}
        raise RuntimeError(f"failed to notify Stitch Control for {rel_path}")


def resolve_stitch_control_from_env(expected_mode: str) -> StitchControlTarget | None:
    """Resolve `(control_url, start_id, mode)` from env overrides or Spindle's shared KV."""
    control_url = os.environ.get("SPINDLE_STITCH_CONTROL_URL")
    start_id = os.environ.get("SPINDLE_STITCH_START_ID")
    if control_url and start_id:
        return StitchControlTarget(
            control_url=control_url.rstrip("/"),
            start_id=start_id,
            mode=os.environ.get("SPINDLE_LORA_SYNC_MODE", expected_mode),
        )

    pool_app_name = os.environ.get("SPINDLE_LORA_POOL_APP_NAME")
    if not pool_app_name:
        return None

    from spindle.providers.modal.kv import shared_kv
    from spindle.providers.modal.lora_pool import LoraPoolSpec

    key = f"lora_pool:{pool_app_name}"
    record = asyncio.run(shared_kv().get(key))
    if not (
        isinstance(record, dict)
        and record.get("control_url")
        and record.get("start_id")
    ):
        frontend = os.environ.get("SPINDLE_APP_NAME")
        definition_id = os.environ.get("SPINDLE_DEFINITION_ID")
        if frontend and definition_id:
            spec = LoraPoolSpec(definition_id, frontend)
            modal.Function.from_name(frontend, "ensure_lora_pool").remote(
                spec.as_dict()
            )
            record = asyncio.run(shared_kv().get(key))
    if not (
        isinstance(record, dict)
        and record.get("control_url")
        and record.get("start_id")
    ):
        raise RuntimeError(
            f"Stitch LoRA pool state missing for {pool_app_name}; "
            "control plane must deploy and /start the pool before publishing"
        )
    return StitchControlTarget(
        control_url=str(record["control_url"]).rstrip("/"),
        start_id=str(record["start_id"]),
        mode=str(record.get("mode", expected_mode)),
    )
