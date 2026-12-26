"""Unified Spindle multi-LoRA publication via Stitch v0.2.1 MultiLoraSync (codec='auto')."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import modal
from stitch import ModeConflictError, MultiLoraSync

from spindle.deployments import LORA_SYNC_MODES

REQUIRED_PEFT_FILES = ("adapter_model.safetensors", "adapter_config.json")
DEFAULT_IN_PLACE_KEEP = 2
LoraCodec = Literal["auto", "bpxz", "safetensors"]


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


class CoalescedCommitter:
    """Writes that finish during a commit share the next commit and its outcome."""

    def __init__(self, commit_fn: Callable[[], None]) -> None:
        self._commit_fn = commit_fn
        self._commit_lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self._pending: Future[None] | None = None

    def commit(self) -> None:
        with self._batch_lock:
            leader = self._pending is None
            if self._pending is None:
                self._pending = Future()
            batch = self._pending

        if leader:
            with self._commit_lock:
                with self._batch_lock:
                    self._pending = None
                try:
                    self._commit_fn()
                except BaseException as exc:
                    batch.set_exception(exc)
                else:
                    batch.set_result(None)
        batch.result()


def _validate_adapter_id(model_id: str) -> None:
    if not model_id or Path(model_id).name != model_id or model_id in {".", ".."}:
        raise ValueError(f"invalid LoRA adapter model_id: {model_id!r}")


def _validate_version(version: int) -> None:
    if isinstance(version, bool) or not isinstance(version, int) or version <= 0:
        raise ValueError(f"invalid LoRA adapter version: {version!r}")


def adapters_root_from_env(fallback: str | Path | None = None) -> Path:
    root = (
        os.environ.get("SPINDLE_STITCH_ADAPTERS_ROOT")
        or (str(fallback) if fallback is not None else None)
        or os.environ.get("SPINDLE_BULLETIN_ROOT")
    )
    if not root:
        raise RuntimeError(
            "SPINDLE_STITCH_ADAPTERS_ROOT or SPINDLE_BULLETIN_ROOT must be set"
        )
    return Path(root)


def adapters_volume_from_env(fallback: str | None = None) -> str | None:
    return (
        os.environ.get("SPINDLE_STITCH_ADAPTERS_VOLUME")
        or fallback
        or os.environ.get("SPINDLE_BULLETIN_VOLUME")
        or None
    )


def lora_sync_mode_from_env(default: str = "in_place") -> str:
    mode = os.environ.get("SPINDLE_LORA_SYNC_MODE", default)
    if mode not in LORA_SYNC_MODES:
        raise ValueError(
            f"invalid SPINDLE_LORA_SYNC_MODE {mode!r}; expected one of {LORA_SYNC_MODES}"
        )
    return mode


def _version_json_bytes(model_id: str, version: int) -> bytes:
    return json.dumps(
        {"adapter": model_id, "version": version},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _rank_world(process_group: object) -> tuple[int, int]:
    try:
        import torch.distributed as dist

        if process_group is not None:
            group = cast(Any, process_group)
            return dist.get_rank(group), dist.get_world_size(group)
        if dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except ImportError:
        pass
    return 0, 1


def _dist_barrier(process_group: object) -> None:
    if process_group is None:
        return
    import torch.distributed as dist

    dist.barrier(group=cast(Any, process_group))


def _dist_broadcast_str(value: str, process_group: object) -> str:
    if process_group is None:
        return value
    import torch.distributed as dist

    box: list[Any] = [value]
    dist.broadcast_object_list(box, src=0, group=cast(Any, process_group))
    return str(box[0])


class StitchAdapterPublisher:
    """Publishes multi-LoRA adapters via Stitch v0.2.1 MultiLoraSync (codec='auto')."""

    def __init__(
        self,
        adapters_root: str | Path,
        *,
        mode: str = "in_place",
        commit: Callable[[], None] | None = None,
        resolve_control: Callable[[], StitchControlTarget | None] | None = None,
        sync_factory: Callable[..., Any] | None = None,
        process_group: object = None,
        codec: LoraCodec = "auto",
        timeout: float = 300.0,
        in_place_keep: int = DEFAULT_IN_PLACE_KEEP,
        keyframe_interval: int = 32,
        bpxz_min_bytes: int = 16 << 20,
    ) -> None:
        if mode not in LORA_SYNC_MODES:
            raise ValueError(
                f"invalid Stitch adapter sync mode {mode!r}; expected one of {LORA_SYNC_MODES}"
            )
        if codec not in ("auto", "bpxz", "safetensors"):
            raise ValueError(
                f"unsupported LoRA codec {codec!r}; expected 'auto', 'bpxz', or 'safetensors'"
            )
        self.adapters_root = Path(adapters_root)
        self.mode = mode
        self._commit = commit
        self._resolve_control = resolve_control
        self._sync_factory = sync_factory
        self._process_group = process_group
        self._codec: LoraCodec = codec
        self._timeout = timeout
        self._in_place_keep = max(1, int(in_place_keep))
        self._keyframe_interval = max(1, int(keyframe_interval))
        self._bpxz_min_bytes = max(0, int(bpxz_min_bytes))
        self._lock = threading.Lock()
        self._cached_target: StitchControlTarget | None = None
        self._cached_sync: Any = None

    def sampler_weights_dir(self, model_id: str) -> Path:
        _validate_adapter_id(model_id)
        return self.adapters_root / model_id / "sampler_weights"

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

    def _ensure_sync(
        self, *, refresh: bool = False
    ) -> tuple[Any, StitchControlTarget] | tuple[None, None]:
        target = self._get_target(refresh=refresh)
        if target is None:
            return None, None
        with self._lock:
            sync = self._cached_sync
            recreate = (
                sync is None
                or getattr(sync.client, "control_url", None) != target.control_url
            )
            if recreate:
                if self._sync_factory is not None:
                    sync = self._sync_factory(
                        target.control_url,
                        self.adapters_root,
                        commit=self._commit,
                        codec=self._codec,
                        keep=self._in_place_keep,
                        keyframe_interval=self._keyframe_interval,
                        bpxz_min_bytes=self._bpxz_min_bytes,
                        process_group=self._process_group,
                        timeout=self._timeout,
                    )
                else:
                    sync = MultiLoraSync(
                        target.control_url,
                        self.adapters_root,
                        upload_mode="none" if self._commit is None else "auto",
                        commit=self._commit,
                        codec=self._codec,
                        keyframe_interval=self._keyframe_interval,
                        bpxz_min_bytes=self._bpxz_min_bytes,
                        keep=self._in_place_keep,
                        process_group=self._process_group,
                        timeout=self._timeout,
                    )
                self._cached_sync = sync
            needs_attach = recreate or refresh or sync.start_id != target.start_id
        if needs_attach:
            sync.attach(target.start_id)
            sync.refresh_capabilities()
        return sync, target

    def publish_tensors(
        self,
        model_id: str,
        version: int,
        tensors: Mapping[str, Any] | Callable[[], Iterable[Iterable[tuple[str, Any]]]],
        *,
        adapter_config: Mapping[str, Any],
        snapshot: bool | None = None,
        force_keyframe: bool = False,
        extra_files: Mapping[str, bytes] | None = None,
    ) -> dict[str, Any]:
        """Stream PEFT tensors into Stitch MultiLoraSync with 409 refresh retry."""
        _validate_adapter_id(model_id)
        _validate_version(version)
        is_snapshot = (self.mode == "snapshot") if snapshot is None else snapshot
        merged_extra: dict[str, bytes] = {
            "version.json": _version_json_bytes(model_id, version),
            **(dict(extra_files) if extra_files else {}),
        }

        sync, target = self._ensure_sync(refresh=False)
        if sync is None or target is None:
            return self._write_local_tensors(
                model_id,
                version,
                tensors,
                adapter_config=adapter_config,
                is_snapshot=is_snapshot,
                extra_files=merged_extra,
            )

        for attempt in range(2):
            try:
                with sync.publish_adapter(
                    model_id,
                    version,
                    adapter_config=adapter_config,
                    lora_name=None if is_snapshot else model_id,
                    snapshot=is_snapshot,
                    force_keyframe=force_keyframe,
                    extra_files=merged_extra,
                ) as session:
                    if callable(tensors):
                        for bucket in tensors():
                            session.submit_bucket(bucket)
                    else:
                        session.submit_bucket(tensors.items())
                return {
                    **(session.publication or {}),
                    "mode": "snapshot" if is_snapshot else "in_place",
                    "withdrawn": False,
                    "barrier": session.barrier,
                    "metrics": session.metrics,
                }
            except ModeConflictError:
                if attempt == 0:
                    prev_target = target
                    sync, target = self._ensure_sync(refresh=True)
                    if (
                        sync is not None
                        and target is not None
                        and target != prev_target
                    ):
                        continue
                raise
        raise RuntimeError(
            f"failed to publish Stitch adapter {model_id} version {version}"
        )

    def publish_dir(
        self,
        model_id: str,
        version: int,
        source_dir: Path,
        *,
        capture_id: str | None = None,
        snapshot: bool | None = None,
        force_keyframe: bool = False,
    ) -> dict[str, Any]:
        """Publish an exported PEFT directory (`adapter_model.safetensors` + `adapter_config.json`)."""
        _validate_adapter_id(model_id)
        _validate_version(version)
        for filename in REQUIRED_PEFT_FILES:
            if not (source_dir / filename).is_file():
                raise FileNotFoundError(
                    f"missing {filename} in staged adapter {source_dir}"
                )
        adapter_config = json.loads(
            (source_dir / "adapter_config.json").read_text(encoding="utf-8")
        )
        sync, target = self._ensure_sync(refresh=False)
        if sync is None or target is None:
            return self._publish_raw_dir(
                model_id,
                version,
                source_dir,
                capture_id=capture_id,
                snapshot=snapshot,
            )
        try:
            from safetensors.torch import load_file

            tensors = load_file(str(source_dir / "adapter_model.safetensors"))
        except ImportError:
            return self._publish_raw_dir(
                model_id,
                version,
                source_dir,
                capture_id=capture_id,
                snapshot=snapshot,
            )
        return self.publish_tensors(
            model_id,
            version,
            tensors,
            adapter_config=adapter_config,
            snapshot=snapshot,
            force_keyframe=force_keyframe,
        )

    def withdraw(
        self,
        model_id: str,
        *,
        lora_name: str | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        """Withdraw (unload) one adapter across serving engines with 409 refresh retry."""
        _validate_adapter_id(model_id)
        sync, target = self._ensure_sync(refresh=False)
        if sync is None or target is None:
            return {
                "path": path,
                "lora_name": lora_name if path is not None else (lora_name or model_id),
                "withdrawn": True,
            }
        for attempt in range(2):
            try:
                return sync.withdraw_adapter(
                    model_id,
                    lora_name=lora_name,
                    path=path,
                )
            except ModeConflictError:
                if attempt == 0:
                    prev_target = target
                    sync, target = self._ensure_sync(refresh=True)
                    if (
                        sync is not None
                        and target is not None
                        and target != prev_target
                    ):
                        continue
                raise
        raise RuntimeError(f"failed to withdraw Stitch adapter {model_id}")

    def _write_local_tensors(
        self,
        model_id: str,
        version: int,
        tensors: Mapping[str, Any] | Callable[[], Iterable[Iterable[tuple[str, Any]]]],
        *,
        adapter_config: Mapping[str, Any],
        is_snapshot: bool,
        extra_files: Mapping[str, bytes],
    ) -> dict[str, Any]:
        from stitch.lora import write_safetensors_file

        rank, world = _rank_world(self._process_group)
        tag = _dist_broadcast_str(
            secrets.token_hex(4) if rank == 0 else "", self._process_group
        )
        sw = self.sampler_weights_dir(model_id)
        version_name = f".v{version:06d}-{tag}"
        target_dir = sw / version_name
        if rank == 0:
            target_dir.mkdir(parents=True, exist_ok=True)
        _dist_barrier(self._process_group)

        flat: dict[str, Any] = {}
        if callable(tensors):
            for bucket in tensors():
                for name, tensor in bucket:
                    flat[name] = tensor
        else:
            flat.update(tensors)

        if flat:
            shard_name = (
                "adapter_model.safetensors"
                if world == 1
                else f"adapter_model-r{rank:05d}.safetensors"
            )
            write_safetensors_file(target_dir / shard_name, flat)
        _dist_barrier(self._process_group)
        if rank == 0:
            for fname, payload in extra_files.items():
                (target_dir / fname).write_bytes(payload)
            (target_dir / "adapter_config.json").write_text(
                json.dumps(dict(adapter_config), indent=2), encoding="utf-8"
            )
        _dist_barrier(self._process_group)
        if self._commit is not None and os.environ.get("LOCAL_RANK", "0") == "0":
            self._commit()
        _dist_barrier(self._process_group)
        rel_path = f"{model_id}/sampler_weights/{version_name}"
        return {
            "path": rel_path,
            "lora_name": None if is_snapshot else model_id,
            "weight_version": None if is_snapshot else str(version),
            "mode": "snapshot" if is_snapshot else "in_place",
            "withdrawn": False,
        }

    def _publish_raw_dir(
        self,
        model_id: str,
        version: int,
        source_dir: Path,
        *,
        capture_id: str | None,
        snapshot: bool | None,
    ) -> dict[str, Any]:
        """Fallback for environments without torch (e.g. pure-CPU tests copying raw bytes)."""
        is_snapshot = (self.mode == "snapshot") if snapshot is None else snapshot
        tag = capture_id or secrets.token_hex(4)
        sw = self.sampler_weights_dir(model_id)
        sw.mkdir(parents=True, exist_ok=True)
        version_name = f".v{version:06d}-{tag}"
        target_dir = sw / version_name
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(source_dir, target_dir)
        (target_dir / "version.json").write_bytes(
            _version_json_bytes(model_id, version)
        )
        if self._commit is not None:
            self._commit()
        rel_path = f"{model_id}/sampler_weights/{version_name}"
        sync, target = self._ensure_sync(refresh=False)
        if sync is None or target is None:
            return {
                "path": rel_path,
                "lora_name": None if is_snapshot else model_id,
                "weight_version": None if is_snapshot else str(version),
                "mode": "snapshot" if is_snapshot else "in_place",
                "withdrawn": False,
            }
        for attempt in range(2):
            try:
                barrier = sync.client.publish_adapter(
                    path=rel_path,
                    lora_name=None if is_snapshot else model_id,
                    weight_version=None if is_snapshot else str(version),
                    withdrawn=False,
                    start=-1,
                    start_id=target.start_id,
                )
                return {
                    "path": rel_path,
                    "lora_name": None if is_snapshot else model_id,
                    "weight_version": None if is_snapshot else str(version),
                    "mode": "snapshot" if is_snapshot else "in_place",
                    "withdrawn": False,
                    "barrier": barrier,
                }
            except ModeConflictError:
                if attempt == 0:
                    prev_target = target
                    sync, target = self._ensure_sync(refresh=True)
                    if (
                        sync is not None
                        and target is not None
                        and target != prev_target
                    ):
                        continue
                raise
        raise RuntimeError(f"failed to publish Stitch adapter {rel_path}")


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
