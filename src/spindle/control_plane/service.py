from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath

from stitch.types import VersionRef

from spindle.checkpoint_archives import ArchiveSource, materialize_archive
from spindle.encoding import fingerprint
from spindle.engine.api import EngineApi, FutureStatus
from spindle.errors import (
    ModelLost,
    RecordNotFound,
    RecordUnavailable,
    SequenceConflict,
)
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.contracts import (
    EngineInstance,
    EnginePlatform,
    KeyValueStore,
    SamplingTask,
    SamplingTaskPlatform,
    SamplingTaskStatus,
    SessionKeyValueStores,
)
from spindle.telemetry.metadata import experiment_tags

from .keys import (
    checkpoint_owner_key,
    model_creation_key,
    model_key,
    placement_claim_key,
    placement_key,
    sample_task_key,
    sampler_warm_key,
    sampler_artifact_key,
    sampler_export_result_key,
    sampler_export_submission_key,
    sampling_session_creation_key,
    sampling_session_key,
    session_closed_key,
    session_key,
    session_last_seen_key,
    trainer_demand_key,
    trainer_slot_wait_key,
)
from .queues import SharedSnapshot, read_queues, record_queue_event
from .usage import SessionUsageWriter
from .records import (
    ModelCreationRecord,
    ModelRecord,
    PlacementRecord,
    SamplerArtifactRecord,
    SamplerExportResultRecord,
    SamplerExportSubmissionRecord,
    SampleTaskRecord,
    SamplingSessionCreationRecord,
    SamplingSessionRecord,
    SessionClosedRecord,
    SessionLastSeenRecord,
    SessionRecord,
)


def request_id_for(model_id: str, seq_id: int) -> str:
    return f"{model_id}:{seq_id}"


def parse_request_id(request_id: str) -> tuple[str, int]:
    model_id, _, seq = request_id.rpartition(":")
    if not model_id or not seq.isdigit():
        raise RecordNotFound("future", request_id)
    return model_id, int(seq)


def path_component(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or value in {".", ".."}
        or any(char in value for char in "/\\\0")
    ):
        raise ValueError(f"{label} must be a single path component")
    return value


def checkpoint_tinker_path(model_id: str, name: str) -> str:
    return f"tinker://{model_id}/weights/{name}"


CheckpointListing = Callable[[str | None], Awaitable[Sequence[Mapping[str, object]]]]


class FutureResolutionStatus(StrEnum):
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"
    LOST = "lost"
    RETRYABLE = "retryable"


STARTING_AFTER_S = 30
SLOT_WAIT_WARN_AFTER_S = 60 * 60
WAITER_POLLED_WITHIN_S = 30
SLOT_WAIT_POLL_REFRESH_S = 10
# The Tinker SDK re-polls a pending future at once, so slow down waiting clients.
SLOT_WAIT_RETRY_AFTER_S = 2.0
QUEUE_SNAPSHOT_MAX_AGE_S = 2.0
# Pools scale to zero after five idle minutes by default.
SAMPLER_WARM_FOR_S = 300
SAMPLER_WARM_REFRESH_S = 60


def _elapsed(waited: float) -> str:
    minutes, seconds = divmod(int(waited), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def starting_reason(role: str, model: str, waited: float) -> str:
    return (
        f"starting a {role} for {model} ({_elapsed(waited)} so far). The first "
        "request for a model starts GPUs and loads weights, which can take several "
        "minutes"
    )


def downloading_reason(model: str, waited: float) -> str:
    return (
        f"downloading weights for {model} ({_elapsed(waited)} so far). Weights "
        "download once per model; large models can take an hour or more"
    )


def gpu_capacity_reason(role: str, model: str, gpus: str, waited: float) -> str:
    return (
        f"waiting for {gpus} GPUs to become available to start a {role} for {model} "
        f"({_elapsed(waited)} so far). The request stays queued and the {role} "
        "starts automatically once GPUs free up"
    )


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def trainer_slot_reason(model: str, position: int | None, waited: float) -> str:
    place = f"{_ordinal(position)} in line, " if position else ""
    return (
        f"all trainer slots for {model} are in use; waiting for one to free up "
        f"({place}{_elapsed(waited)} so far)"
    )


class TrainerSlotsBusy(Exception):
    def __init__(self, position: int | None, waited: float) -> None:
        self.position = position
        self.waited = waited


def sampler_pool_key(session: SamplingSessionRecord) -> str:
    return sampler_warm_key(session.engine_definition_id or session.base_model)


@dataclass(frozen=True)
class FutureResolution:
    request_id: str
    status: FutureResolutionStatus
    result: object | None = None
    error: str | None = None
    category: str = "server"
    reason: str | None = None
    queue_state: str = "starting"


@dataclass(frozen=True)
class ModelCreation:
    model: ModelRecord
    request_id: str
    created: bool


class ControlPlane:
    def __init__(
        self,
        kv: KeyValueStore,
        engines: EnginePlatform,
        *,
        sampling_tasks: SamplingTaskPlatform | None = None,
        session_idle_timeout: float | None = None,
        session_id_factory: Callable[[], str] = lambda: str(uuid.uuid4()),
        clock: Callable[[], float] = time.time,
        ensure_sampling_pool: Callable[[SamplingSessionRecord], Awaitable[None]]
        | None = None,
        sampling_task_stores: SessionKeyValueStores | None = None,
        read_checkpoint_metadata: Callable[[str], Awaitable[Mapping[str, object]]]
        | None = None,
        read_sampler_artifact: Callable[[str], Awaitable[SamplerArtifactRecord]]
        | None = None,
        write_sampler_artifact: Callable[[SamplerArtifactRecord], Awaitable[None]]
        | None = None,
        reconcile_trainers: Callable[[str], Awaitable[bool | None]] | None = None,
        prepare_model: Callable[[ModelRecord], Awaitable[None]] | None = None,
        downloading_weights: Callable[[str], Awaitable[float | None]] | None = None,
        trainer_autoscaling: Callable[[str], bool] = lambda _: False,
        list_checkpoints: CheckpointListing | None = None,
        delete_checkpoint: Callable[[str], Awaitable[None]] | None = None,
        checkpoint_root: str = "/checkpoints",
        bulletin_root: str = "/bulletin",
        export_archive: Callable[[ArchiveSource], Awaitable[Path]] | None = None,
        creation_error: Callable[[str], Awaitable[str | None]] | None = None,
        trainer_gpu_wait: Callable[[str], Awaitable[str | None]] | None = None,
        trainer_slots: Callable[[str], int | None] = lambda _: None,
        usage: SessionUsageWriter | None = None,
        owner: str | None = None,
        record_checkpoint_owner: Callable[[str, str], Awaitable[None]] | None = None,
        owns_checkpoint: Callable[[str, str], Awaitable[bool]] | None = None,
        checkpoint_has_owner: Callable[[str], Awaitable[bool]] | None = None,
        allow_unowned_checkpoints: bool = False,
    ) -> None:
        self.kv = kv
        self.engines = engines
        self.sampling_tasks = sampling_tasks
        self.session_idle_timeout = session_idle_timeout
        self.session_id_factory = session_id_factory
        self.clock = clock
        self.ensure_sampling_pool = ensure_sampling_pool
        self.sampling_task_stores = sampling_task_stores
        self.read_checkpoint_metadata = read_checkpoint_metadata
        self.read_sampler_artifact = read_sampler_artifact
        self.write_sampler_artifact = write_sampler_artifact
        self.reconcile_trainers = reconcile_trainers
        self.prepare_model = prepare_model
        self.downloading_weights = downloading_weights
        self.trainer_autoscaling = trainer_autoscaling
        self.list_checkpoints = list_checkpoints
        self.delete_checkpoint = delete_checkpoint
        self.checkpoint_root = checkpoint_root
        self.bulletin_root = bulletin_root
        self.export_archive = export_archive
        self.creation_error = creation_error
        self.trainer_gpu_wait = trainer_gpu_wait
        self.trainer_slots = trainer_slots
        self.usage = usage
        self.owner = owner
        self.record_checkpoint_owner = record_checkpoint_owner
        self.owns_checkpoint = owns_checkpoint
        self.checkpoint_has_owner = checkpoint_has_owner
        self.allow_unowned_checkpoints = allow_unowned_checkpoints
        self._queue = SharedSnapshot(
            lambda _: read_queues(self.kv, self.engines),
            lambda: self.clock(),
            QUEUE_SNAPSHOT_MAX_AGE_S,
        )
        self._session_touches: dict[str, asyncio.Task] = {}
        self._route_reads: dict[str, asyncio.Task] = {}
        self._sampler_warm_at: dict[str, float] = {}

    async def create_session(
        self,
        *,
        tags: tuple[str, ...] = (),
        user_metadata: dict[str, str] | None = None,
        sdk_version: str | None = None,
    ) -> SessionRecord:
        now = self.clock()
        session = SessionRecord(
            session_id=self.session_id_factory(),
            created_at=now,
            tags=tags,
            user_metadata=user_metadata,
            sdk_version=sdk_version,
        )
        await self.kv.put_if_absent(
            session_key(session.session_id),
            session.model_dump(mode="json"),
        )
        await self.kv.put(
            session_last_seen_key(session.session_id),
            SessionLastSeenRecord(
                session_id=session.session_id,
                seen_at=now,
            ).model_dump(mode="json"),
        )
        if self.usage is not None:
            self.usage.put_session(session.session_id, user_metadata)
        return session

    async def heartbeat(self, session_id: str) -> SessionLastSeenRecord:
        return await self._touch_session(session_id)

    async def close_session(
        self,
        session_id: str,
        reason: str,
    ) -> SessionClosedRecord:
        if await self.kv.get(session_key(session_id)) is None:
            raise RecordNotFound("session", session_id)
        closed = SessionClosedRecord(
            session_id=session_id,
            reason=reason,
            closed_at=self.clock(),
        )
        inserted = await self.kv.put_if_absent(
            session_closed_key(session_id),
            closed.model_dump(mode="json"),
        )
        await self._unload_session_models(session_id)
        return SessionClosedRecord.model_validate(inserted.value)

    async def create_model(
        self,
        *,
        session_id: str,
        model_seq_id: int,
        definition_id: str,
        spec: dict[str, object],
        model_id: str | None = None,
    ) -> ModelCreation:
        await self._touch_session(session_id)
        mark = fingerprint(
            "create_model",
            {
                "definition_id": definition_id,
                "spec": spec,
            },
        )
        anchor = ModelCreationRecord(
            session_id=session_id,
            model_seq_id=model_seq_id,
            model_id=model_id or self._model_id(session_id, model_seq_id),
            fingerprint=mark,
            created_at=self.clock(),
        )
        inserted = await self.kv.put_if_absent(
            model_creation_key(session_id, model_seq_id),
            anchor.model_dump(mode="json"),
        )
        stored = ModelCreationRecord.model_validate(inserted.value)
        if stored.fingerprint != mark:
            raise SequenceConflict(session_id, model_seq_id)

        model = ModelRecord(
            model_id=stored.model_id,
            session_id=session_id,
            model_seq_id=model_seq_id,
            engine_definition_id=definition_id,
            spec=spec,
            created_at=stored.created_at,
        )
        existing_model = await self.kv.get(model_key(model.model_id))
        if existing_model is None and self.prepare_model is not None:
            await self.prepare_model(model)
        model_insert = await self.kv.put_if_absent(
            model_key(model.model_id),
            model.model_dump(mode="json"),
        )
        model = ModelRecord.model_validate(model_insert.value)
        if model_insert.created:
            await self.record_model_owner(model.model_id)
            if self.usage is not None:
                self.usage.model_used(model.model_id, session_id)
            await asyncio.gather(
                self.kv.put(
                    trainer_demand_key(model.model_id),
                    {
                        "model_id": model.model_id,
                        "definition_id": definition_id,
                        "created_at": model.created_at,
                    },
                ),
                record_queue_event(
                    self.kv, "added", model.model_id, definition_id, model.created_at
                ),
            )
            if self.reconcile_trainers is not None:
                await self.reconcile_trainers(definition_id)
        return ModelCreation(
            model,
            request_id_for(model.model_id, 0),
            inserted.created,
        )

    async def record_model_owner(self, model_id: str) -> None:
        await self.kv.put(checkpoint_owner_key(model_id), True)
        if self.owner is not None and self.record_checkpoint_owner is not None:
            await self.record_checkpoint_owner(self.owner, model_id)

    async def _owns_model(
        self,
        model_id: str,
        *,
        metadata: Mapping[str, object] | None = None,
        artifact: SamplerArtifactRecord | None = None,
        require_owner: bool = False,
    ) -> bool:
        # Explicit owner stamped on metadata or sampler artifact is authoritative.
        if artifact is not None and artifact.owner is not None:
            return self.owner is not None and artifact.owner == self.owner
        if metadata is not None:
            stamped = metadata.get("owner")
            if isinstance(stamped, str) and stamped:
                return self.owner is not None and stamped == self.owner
        if await self.kv.get(model_key(model_id)) is not None:
            return True
        if await self.kv.get(checkpoint_owner_key(model_id)):
            return True
        if (
            self.owner is not None
            and self.owns_checkpoint is not None
            and await self.owns_checkpoint(self.owner, model_id)
        ):
            return True
        if self.usage is not None and await asyncio.to_thread(
            self.usage.sink.has_model, model_id
        ):
            return True
        if require_owner:
            return bool(
                self.owner is not None
                and artifact is None
                and self.allow_unowned_checkpoints
                and (
                    self.checkpoint_has_owner is None
                    or not await self.checkpoint_has_owner(model_id)
                )
            )
        if self.owner is not None:
            if artifact is None and self.allow_unowned_checkpoints:
                return (
                    self.checkpoint_has_owner is None
                    or not await self.checkpoint_has_owner(model_id)
                )
            return False
        if self.checkpoint_has_owner is not None and await self.checkpoint_has_owner(
            model_id
        ):
            return False
        return True

    async def _authorize_model(
        self,
        model_id: str,
        *,
        kind: str = "training run",
        key: str | None = None,
        metadata: Mapping[str, object] | None = None,
        artifact: SamplerArtifactRecord | None = None,
        require_owner: bool = False,
    ) -> None:
        if not await self._owns_model(
            model_id,
            metadata=metadata,
            artifact=artifact,
            require_owner=require_owner,
        ):
            raise RecordNotFound(kind, model_id if key is None else key)

    async def checkpoints(
        self,
        training_run_id: str | None,
    ) -> list[dict[str, object]]:
        if self.list_checkpoints is None:
            raise RecordUnavailable("checkpoint", "listing", "unconfigured")
        if training_run_id is not None:
            path_component(training_run_id, "training_run_id")
        raw_entries = [
            dict(entry) for entry in await self.list_checkpoints(training_run_id)
        ]
        entries: list[dict[str, object]] = []
        owned_without_stamp: dict[str, bool] = {}
        for entry in raw_entries:
            model_id = str(entry["model_id"])
            raw_metadata = entry.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, Mapping) else None
            stamped = metadata.get("owner") if metadata is not None else None
            if isinstance(stamped, str) and stamped:
                allowed = await self._owns_model(model_id, metadata=metadata)
            else:
                if model_id not in owned_without_stamp:
                    owned_without_stamp[model_id] = await self._owns_model(model_id)
                allowed = owned_without_stamp[model_id]
            if allowed:
                entries.append(entry)
        entries.sort(key=lambda entry: float(entry["time"]), reverse=True)  # ty: ignore[invalid-argument-type]
        return entries

    async def checkpoint(
        self, training_run_id: str, checkpoint_id: str
    ) -> dict[str, object]:
        name = path_component(checkpoint_id.removeprefix("weights/"), "checkpoint_id")
        for entry in await self.checkpoints(training_run_id):
            if entry["name"] == name:
                return entry
        raise RecordNotFound(
            "checkpoint", checkpoint_tinker_path(training_run_id, name)
        )

    async def _read_archive_metadata(
        self, directory: str, checkpoint_id: str
    ) -> Mapping[str, object]:
        try:
            if self.read_checkpoint_metadata is None:
                metadata = json.loads(
                    await asyncio.to_thread(
                        (Path(directory) / "metadata.json").read_bytes
                    )
                )
            else:
                metadata = await self.read_checkpoint_metadata(directory)
        except FileNotFoundError:
            raise RecordNotFound("checkpoint", checkpoint_id) from None
        if not isinstance(metadata, Mapping):
            raise ValueError("Missing checkpoint metadata")
        return metadata

    async def checkpoint_archive(
        self, run: str, checkpoint_id: str
    ) -> tuple[Path, int]:
        path_component(run, "training_run_id")
        kind, separator, name = checkpoint_id.partition("/")
        if not separator:
            kind, name = "weights", checkpoint_id
        path_component(name, "checkpoint name")
        expires_at = None
        artifact: SamplerArtifactRecord | None = None
        directory: str | None = None
        if kind == "sampler_weights" and name != "latest":
            model_path = f"tinker://{run}/{kind}/{name}"
            artifact = await self._find_sampler_artifact(model_path)
            canonical = self._sampler_model_path(run, name)
            if artifact is None and canonical != model_path:
                artifact = await self._find_sampler_artifact(canonical)
            if artifact is None or run not in (
                artifact.model_id,
                f"{artifact.model_id}:train:0",
            ):
                raise RecordNotFound("checkpoint", checkpoint_id)
            model_id = path_component(artifact.model_id, "model_id")
            await self._authorize_model(
                model_id,
                kind="checkpoint",
                key=checkpoint_id,
                artifact=artifact,
                require_owner=True,
            )
            expires_at = artifact.expires_at
            self._check_expiry("checkpoint", checkpoint_id, expires_at)
            ref = VersionRef(model_id, artifact.publish_version)
            source = ArchiveSource(
                str(SnapshotBulletin(self.bulletin_root).snapshot_dir(ref)),
                ref.identity,
                sampler=True,
                base_model=artifact.base_model,
                definition_id=artifact.engine_definition_id,
            )
        elif kind == "weights":
            directory = self.resolve_checkpoint_path(checkpoint_tinker_path(run, name))
            metadata = await self._read_archive_metadata(directory, checkpoint_id)
            await self._authorize_model(
                run,
                kind="checkpoint",
                key=checkpoint_id,
                metadata=metadata,
                require_owner=True,
            )
            saved_format = metadata.get("checkpoint_format")
            param = metadata.get("parameterization")
            if saved_format == "miles_torch_dist":
                raise ValueError(
                    "Checkpoints in the legacy miles_torch_dist format cannot be "
                    "exported as portable PEFT archives; restore on a Miles v0.1.x "
                    "trainer and save a sampler checkpoint with "
                    "save_weights_for_sampler, or copy the checkpoint directly from "
                    "the checkpoints volume."
                )
            if isinstance(param, Mapping) and param.get("type") == "full":
                raise ValueError(
                    "Full-parameter checkpoints cannot be exported as portable PEFT "
                    "archives; copy the checkpoint directly from the checkpoints "
                    "volume."
                )
            definition = metadata.get("engine_definition_id")
            source = ArchiveSource(
                directory,
                fingerprint("metadata", metadata),
                definition_id=definition
                if metadata.get("backend") == "miles" and isinstance(definition, str)
                else None,
            )
        else:
            raise ValueError("Expected weights/<name> or sampler_weights/<name>")
        try:
            if self.export_archive is None:
                path = await asyncio.to_thread(materialize_archive, source)
            else:
                path = await self.export_archive(source)
        except FileNotFoundError:
            raise RecordNotFound("checkpoint", checkpoint_id) from None
        # Re-verify the source generation still exists before signing a download URL.
        if kind == "weights":
            assert directory is not None
            current = await self._read_archive_metadata(directory, checkpoint_id)
            if fingerprint("metadata", current) != source.generation:
                raise RecordNotFound("checkpoint", checkpoint_id)
        else:
            assert artifact is not None
            current_artifact = await self._find_sampler_artifact(artifact.model_path)
            if (
                current_artifact is None
                or current_artifact.model_id != artifact.model_id
                or current_artifact.publish_version != artifact.publish_version
            ):
                raise RecordNotFound("checkpoint", checkpoint_id)
        self._check_expiry("checkpoint", checkpoint_id, expires_at)
        expires = self.clock() + 900
        return path, int(
            min(expires, expires_at) if expires_at is not None else expires
        )

    def checkpoint_record(self, entry: Mapping[str, object]) -> dict[str, object]:
        model_id, name = str(entry["model_id"]), str(entry["name"])
        return {
            "checkpoint_id": f"weights/{name}",
            "checkpoint_type": "training",
            "time": datetime.fromtimestamp(float(entry["time"]), UTC).isoformat(),  # ty: ignore[invalid-argument-type]
            "tinker_path": checkpoint_tinker_path(model_id, name),
            "size_bytes": entry.get("size_bytes"),
        }

    async def training_runs(self) -> list[dict[str, object]]:
        runs: dict[str, list[dict[str, object]]] = defaultdict(list)
        for entry in await self.checkpoints(None):
            runs[str(entry["model_id"])].append(entry)
        return [self._training_run(entries) for entries in runs.values()]

    async def training_run(self, training_run_id: str) -> dict[str, object]:
        entries = await self.checkpoints(training_run_id)
        if not entries and training_run_id.endswith(":train:0"):
            # Sampler paths name a model's run "<model_id>:train:0".
            entries = await self.checkpoints(training_run_id.removesuffix(":train:0"))
        if not entries:
            raise RecordNotFound("training run", training_run_id)
        return self._training_run(entries)

    def _training_run(self, entries: list[dict[str, object]]) -> dict[str, object]:
        latest = self.checkpoint_record(entries[0])
        metadata = next(
            (
                entry["metadata"]
                for entry in entries
                if isinstance(entry.get("metadata"), Mapping)
            ),
            {},
        )
        lora_config = metadata.get("lora_config") or {}
        parameterization = metadata.get("parameterization") or {}
        return {
            "training_run_id": str(entries[0]["model_id"]),
            "base_model": metadata.get("base_model") or "",
            "model_owner": "spindle",
            "is_lora": parameterization.get("type") == "lora",
            "lora_rank": lora_config.get("rank"),
            "last_request_time": latest["time"],
            "last_checkpoint": latest,
        }

    async def remove_checkpoint(self, training_run_id: str, checkpoint_id: str) -> None:
        if self.delete_checkpoint is None:
            raise RecordUnavailable(
                "checkpoint", checkpoint_id, "deletion unconfigured"
            )
        entry = await self.checkpoint(training_run_id, checkpoint_id)
        await self.delete_checkpoint(str(entry["path"]))

    def _checkpoint_parts(self, path: str) -> tuple[str, str]:
        parts = path.removeprefix("tinker://").split("/")
        if not path.startswith("tinker://") or len(parts) != 3 or parts[1] != "weights":
            raise ValueError(f"invalid checkpoint path: {path}")
        run = path_component(parts[0], "training_run_id")
        name = path_component(parts[2], "checkpoint name")
        return run, name

    def resolve_checkpoint_path(self, path: str) -> str:
        run, name = self._checkpoint_parts(path)
        return f"{self.checkpoint_root}/{name}/{run}"

    async def authorize_checkpoint_path(self, path: str) -> str:
        run, name = self._checkpoint_parts(path)
        resolved = f"{self.checkpoint_root}/{name}/{run}"
        metadata: Mapping[str, object] | None = None
        if self.read_checkpoint_metadata is not None:
            try:
                metadata = await self.read_checkpoint_metadata(resolved)
            except FileNotFoundError:
                pass
        await self._authorize_model(run, kind="checkpoint", key=path, metadata=metadata)
        return resolved

    def tinker_path(self, uri: str) -> str:
        parts = PurePosixPath(uri).relative_to(self.checkpoint_root).parts
        if len(parts) != 2:
            raise ValueError(f"invalid checkpoint storage path: {uri}")
        name, model_id = parts
        return checkpoint_tinker_path(model_id, name)

    async def checkpoint_metadata(self, path: str) -> dict[str, object]:
        if self.read_checkpoint_metadata is None:
            raise RecordUnavailable("checkpoint", path, "metadata unavailable")
        run, _ = self._checkpoint_parts(path)
        resolved = self.resolve_checkpoint_path(path)
        try:
            metadata = dict(await self.read_checkpoint_metadata(resolved))
        except FileNotFoundError:
            raise RecordNotFound("checkpoint metadata", resolved) from None
        await self._authorize_model(
            run, kind="checkpoint metadata", key=path, metadata=metadata
        )
        schema_version = metadata.get("schema_version")
        if isinstance(schema_version, bool) or schema_version != 1:
            raise ValueError("unsupported checkpoint metadata")
        saved_base_model = metadata.get("base_model")
        definition_id = metadata.get("engine_definition_id")
        parameterization = metadata.get("parameterization")
        lora_config = metadata.get("lora_config")
        if not isinstance(saved_base_model, str) or not saved_base_model:
            raise ValueError("checkpoint metadata has no base_model")
        if not isinstance(definition_id, str) or not definition_id:
            raise ValueError("checkpoint metadata has no engine_definition_id")
        if not isinstance(parameterization, Mapping) or parameterization.get(
            "type"
        ) not in {"lora", "full"}:
            raise ValueError("checkpoint metadata has invalid parameterization")
        if parameterization["type"] == "lora" and not isinstance(lora_config, Mapping):
            raise ValueError("checkpoint metadata has no lora_config")
        if parameterization["type"] == "full" and lora_config is not None:
            raise ValueError("full checkpoint metadata has lora_config")
        return metadata

    async def create_model_from_checkpoint(
        self,
        *,
        session_id: str,
        model_seq_id: int,
        path: str,
        base_model: str | None,
        user_metadata: dict[str, object] | None,
        optimizer: bool,
        definition_ids: Collection[str] | None = None,
    ) -> ModelCreation:
        metadata = await self.checkpoint_metadata(path)
        path = self.resolve_checkpoint_path(path)
        saved_base_model = metadata["base_model"]
        definition_id = metadata["engine_definition_id"]
        parameterization = metadata["parameterization"]
        lora_config = metadata["lora_config"]
        if base_model is not None and base_model != saved_base_model:
            raise ValueError("base_model does not match checkpoint")
        if definition_ids is not None and definition_id not in definition_ids:
            raise ValueError(f"checkpoint definition {definition_id} is not deployed")
        return await self.create_model(
            session_id=session_id,
            model_seq_id=model_seq_id,
            definition_id=definition_id,  # ty: ignore[invalid-argument-type]
            spec={
                "base_model": saved_base_model,
                "lora_config": dict(lora_config) if lora_config is not None else None,
                "parameterization": dict(parameterization),
                "user_metadata": user_metadata,
                "checkpoint": {
                    "uri": path,
                    "restore_optimizer": optimizer,
                },
            },
            model_id=f"{session_id}:train:{model_seq_id}",
        )

    async def submit_sampler_export(self, request: dict) -> str:
        model_id = str(request["model_id"])
        seq_id = request["seq_id"]
        name = request.get("path")
        sampling_session_seq_id = request.get("sampling_session_seq_id")
        ttl_seconds = request.get("ttl_seconds")
        if isinstance(seq_id, bool) or not isinstance(seq_id, int) or seq_id <= 0:
            raise ValueError("seq_id must be a positive integer")
        if name is not None and (
            not isinstance(name, str)
            or not name
            or name != name.strip()
            or name in {".", "..", "latest"}
            or "/" in name
            or "\\" in name
            or "\0" in name
        ):
            raise ValueError("path must be a non-empty checkpoint name")
        if sampling_session_seq_id is not None and (
            isinstance(sampling_session_seq_id, bool)
            or not isinstance(sampling_session_seq_id, int)
            or sampling_session_seq_id < 0
        ):
            raise ValueError("sampling_session_seq_id must be a non-negative integer")
        if (name is None) == (sampling_session_seq_id is None):
            raise ValueError(
                "exactly one of path and sampling_session_seq_id is required"
            )
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, int)
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive integer")
        model = await self.get_model(model_id)
        await self._open_session(model.session_id)
        if name is not None:
            await self.kv.put(checkpoint_owner_key(model_id), True)
        payload = {
            "path": name,
            "sampling_session_seq_id": sampling_session_seq_id,
            "ttl_seconds": ttl_seconds,
        }
        mark = fingerprint("save_weights_for_sampler", payload)
        anchor = SamplerExportSubmissionRecord(
            model_id=model_id,
            seq_id=seq_id,
            name=name,
            sampling_session_seq_id=sampling_session_seq_id,
            ttl_seconds=ttl_seconds,
            fingerprint=mark,
            created_at=self.clock(),
        )
        inserted = await self.kv.put_if_absent(
            sampler_export_submission_key(model_id, seq_id),
            anchor.model_dump(mode="json"),
        )
        stored = SamplerExportSubmissionRecord.model_validate(inserted.value)
        if stored.fingerprint != mark:
            sdk_retry = (
                stored.name is None
                and name is None
                and stored.ttl_seconds == ttl_seconds
            )
            if not sdk_retry:
                raise SequenceConflict(model_id, seq_id)
        if not inserted.created and await self._completed_sampler_export(stored):
            return request_id_for(model_id, seq_id)
        payload = {
            "path": stored.name,
            "sampling_session_seq_id": stored.sampling_session_seq_id,
            "ttl_seconds": stored.ttl_seconds,
        }
        engine = await self.engine_for(model_id)
        return await engine.save_weights_for_sampler(
            {
                "type": "save_weights_for_sampler",
                "model_id": model_id,
                "seq_id": seq_id,
                "publish_version": seq_id,
                **payload,
            }
        )

    async def create_sampling_session(
        self,
        *,
        session_id: str,
        sampling_session_seq_id: int,
        base_model: str | None = None,
        model_path: str | None = None,
        engine_definition_id: str | None = None,
        definition_ids: Collection[str] | None = None,
    ) -> SamplingSessionRecord:
        await self._touch_session(session_id)
        mark = fingerprint(
            "create_sampling_session",
            {"base_model": base_model, "model_path": model_path},
        )
        key = sampling_session_creation_key(session_id, sampling_session_seq_id)
        value = await self.kv.get(key)
        if value is not None:
            stored = SamplingSessionCreationRecord.model_validate(value)
            if stored.session is not None and stored.fingerprint != mark:
                raise SequenceConflict(session_id, sampling_session_seq_id)
            persisted = await self.kv.get(
                sampling_session_key(stored.sampling_session_id)
            )
            if persisted is not None:
                session = SamplingSessionRecord.model_validate(persisted)
                if stored.session is None and (
                    model_path != session.model_path
                    or (base_model is not None and base_model != session.base_model)
                ):
                    raise SequenceConflict(session_id, sampling_session_seq_id)
                await self._ensure_sampling_pool(session)
                return session
            if stored.session is not None:
                session = SamplingSessionRecord.model_validate(stored.session)
                await self._validate_sampling_session(session)
                await self.kv.put(
                    sampling_session_key(session.sampling_session_id),
                    session.model_dump(mode="json"),
                )
                await self._ensure_sampling_pool(session)
                return session
        model_id = None
        publish_version = None
        export_seq_id = None
        expires_at = None
        latest = False
        telemetry_tags = {}
        if model_path is not None:
            artifact = await self.get_sampler_artifact(model_path)
            telemetry_tags = artifact.telemetry_tags
            if base_model is not None and base_model != artifact.base_model:
                raise ValueError("base_model does not match model_path")
            if (
                engine_definition_id is not None
                and artifact.engine_definition_id is not None
                and engine_definition_id != artifact.engine_definition_id
            ):
                raise ValueError("engine_definition_id does not match model_path")
            base_model = artifact.base_model
            engine_definition_id = artifact.engine_definition_id or engine_definition_id
            if (
                definition_ids is not None
                and engine_definition_id is not None
                and engine_definition_id not in definition_ids
            ):
                raise ValueError(
                    f"checkpoint definition {engine_definition_id} is not deployed"
                )
            model_id = artifact.model_id
            publish_version = artifact.publish_version
            export_seq_id = artifact.export_seq_id
            expires_at = artifact.expires_at
            latest = self._is_latest_sampler_path(model_path)
            if model_path.endswith("/sampler_weights/latest"):
                model_path = self._latest_sampler_model_path(
                    artifact.model_id,
                    artifact.publish_version,
                )
        if not base_model:
            raise ValueError("base_model or model_path is required")
        sampling_session_id = self._sampling_session_id(
            session_id,
            sampling_session_seq_id,
        )
        session = SamplingSessionRecord(
            telemetry_tags=telemetry_tags,
            sampling_session_id=sampling_session_id,
            session_id=session_id,
            sampling_session_seq_id=sampling_session_seq_id,
            base_model=base_model,
            engine_definition_id=engine_definition_id,
            model_path=model_path,
            model_id=model_id,
            publish_version=publish_version,
            latest=latest,
            export_seq_id=export_seq_id,
            expires_at=expires_at,
            created_at=self.clock(),
        )
        anchor = SamplingSessionCreationRecord(
            session_id=session_id,
            sampling_session_seq_id=sampling_session_seq_id,
            sampling_session_id=sampling_session_id,
            fingerprint=mark,
            created_at=session.created_at,
            session=session.model_dump(mode="json"),
        )
        inserted = await self.kv.put_if_absent(
            key,
            anchor.model_dump(mode="json"),
        )
        stored = SamplingSessionCreationRecord.model_validate(inserted.value)
        legacy_mark = fingerprint(
            "create_sampling_session",
            {
                "base_model": base_model,
                "model_path": model_path,
                "model_id": model_id,
                "publish_version": publish_version,
            },
        )
        if stored.fingerprint not in {mark, legacy_mark}:
            raise SequenceConflict(session_id, sampling_session_seq_id)
        if stored.session is not None:
            session = SamplingSessionRecord.model_validate(stored.session)
        await self._validate_sampling_session(session)
        result = await self.kv.put_if_absent(
            sampling_session_key(session.sampling_session_id),
            session.model_dump(mode="json"),
        )
        persisted = SamplingSessionRecord.model_validate(result.value)
        if persisted != session:
            raise SequenceConflict(session_id, sampling_session_seq_id)
        await self._ensure_sampling_pool(persisted)
        return persisted

    async def get_sampler_artifact(
        self,
        model_path: str,
    ) -> SamplerArtifactRecord:
        artifact = await self._find_sampler_artifact(model_path)
        if artifact is None:
            raise RecordNotFound("sampler artifact", model_path)
        await self._authorize_model(
            artifact.model_id,
            kind="sampler artifact",
            key=model_path,
            artifact=artifact,
        )
        self._check_expiry("sampler artifact", model_path, artifact.expires_at)
        return artifact

    async def _find_sampler_artifact(
        self, model_path: str
    ) -> SamplerArtifactRecord | None:
        value = None
        if self.read_sampler_artifact is not None:
            try:
                artifact = await self.read_sampler_artifact(model_path)
            except FileNotFoundError:
                pass
            else:
                value = artifact.model_dump(mode="json")
        if value is None:
            # Older exports and ephemeral latest paths may exist only in the Dict.
            value = await self.kv.get(sampler_artifact_key(model_path))
        if value is None:
            return None
        artifact = SamplerArtifactRecord.model_validate(value)
        if artifact.model_path != model_path:
            raise RecordNotFound("sampler artifact", model_path)
        return artifact

    def _check_expiry(self, kind: str, key: str, expires_at: float | None) -> None:
        if expires_at is not None and expires_at <= self.clock():
            raise RecordUnavailable(kind, key, "expired")

    async def _validate_sampling_session(self, session: SamplingSessionRecord) -> None:
        self._check_expiry(
            "sampling session", session.sampling_session_id, session.expires_at
        )
        await self._open_session(session.session_id)

    async def get_sampling_session(
        self,
        sampling_session_id: str,
    ) -> SamplingSessionRecord:
        value = await self.kv.get(sampling_session_key(sampling_session_id))
        if value is None:
            raise RecordNotFound("sampling session", sampling_session_id)
        session = SamplingSessionRecord.model_validate(value)
        await self._validate_sampling_session(session)
        return session

    async def _ensure_sampling_pool(self, session: SamplingSessionRecord) -> None:
        await self._validate_sampling_session(session)
        if self.ensure_sampling_pool is not None:
            await self.ensure_sampling_pool(session)

    async def submit_sample(self, request: dict) -> str:
        if self.sampling_tasks is None:
            raise RecordUnavailable("sampling", "tasks", "unconfigured")
        sampling_session_id = str(request["sampling_session_id"])
        seq_id = int(request["seq_id"])
        session = await self.get_sampling_session(sampling_session_id)
        mark = fingerprint("sample", request)
        request_id = request_id_for(sampling_session_id, seq_id)
        key = sample_task_key(sampling_session_id, seq_id)
        task_store = self._sampling_task_store(session.session_id)
        candidate = SampleTaskRecord(
            sampling_session_id=sampling_session_id,
            seq_id=seq_id,
            request_id=request_id,
            fingerprint=mark,
            created_at=self.clock(),
        )
        inserted, _ = await asyncio.gather(
            task_store.put_if_absent(key, candidate.model_dump(mode="json")),
            self._share_session_touch(session.session_id),
        )
        stored = SampleTaskRecord.model_validate(inserted.value)
        if stored.fingerprint != mark:
            raise SequenceConflict(sampling_session_id, seq_id)
        if stored.task_id is not None:
            return request_id
        if self.ensure_sampling_pool is not None:
            await self.ensure_sampling_pool(session)
        task_id = await self.sampling_tasks.submit(
            SamplingTask(
                request_id=request_id,
                session_id=session.session_id,
                sampling_session_id=sampling_session_id,
                base_model=session.base_model,
                engine_definition_id=session.engine_definition_id,
                model_path=session.model_path,
                model_id=session.model_id,
                publish_version=session.publish_version,
                payload=request,
                latest=session.latest,
                accepted_at=stored.created_at,
                telemetry_tags=session.telemetry_tags,
            )
        )
        await task_store.put(
            key,
            stored.model_copy(update={"task_id": task_id}).model_dump(mode="json"),
        )
        return request_id

    async def engine_for(self, model_id: str) -> EngineApi:
        pending = self._route_reads.get(model_id)
        if pending is None or pending.done():
            pending = asyncio.create_task(self._read_route(model_id))
            self._route_reads[model_id] = pending
        model, placement = await asyncio.shield(pending)
        if self.usage is not None:
            # Also covers models created before usage was recorded.
            self.usage.model_used(model_id, model.session_id)
        if placement is None:
            await self._touch_session(model.session_id)
            if await self._lost(model_id):
                raise ModelLost(model_id)
            raise RecordUnavailable("model", model_id, "unplaced")
        _, instance = await asyncio.gather(
            self._touch_session(model.session_id), self._live_instance(placement)
        )
        return self.engines.client(instance.instance_id)

    async def _read_route(self, model_id: str):
        try:
            return await asyncio.gather(
                self.get_model(model_id), self._placement(model_id)
            )
        finally:
            self._route_reads.pop(model_id, None)

    async def unload_model(self, model_id: str) -> str:
        model = await self._unload_model(model_id)
        if self.reconcile_trainers is not None:
            await self.reconcile_trainers(model.engine_definition_id)
        return f"{model.model_id}:unload"

    async def _unload_model(self, model_id: str) -> ModelRecord:
        model = await self.get_model(model_id)
        placement = await self._placement(model.model_id)
        if placement is not None:
            instance = await self.engines.get_instance(placement.engine_instance_id)
            if instance is not None and not instance.terminal:
                await self.engines.client(instance.instance_id).unload_model(
                    model.model_id
                )
                await self._release_placement(
                    placement.model_id, placement.engine_definition_id
                )
            else:
                await self.kv.delete(placement_key(model.model_id))
        await self._forget_demand(model.model_id)
        return model

    async def retrieve(
        self,
        request_id: str,
        timeout: float = 0.0,
    ) -> FutureResolution:
        if request_id.endswith(":unload"):
            model = await self.get_model(request_id.rsplit(":", 1)[0])
            return FutureResolution(
                request_id,
                FutureResolutionStatus.COMPLETE,
                result={"type": "unload_model", "model_id": model.model_id},
            )
        model_id, seq_id = parse_request_id(request_id)
        if model_id.startswith("sample-"):
            return await self._retrieve_sample(request_id, model_id, seq_id, timeout)
        model = await self.get_model(model_id)
        if seq_id == 0:
            return await self._retrieve_creation(request_id, model, timeout)
        export = await self._sampler_export_submission(model_id, seq_id)
        if export is not None:
            completed = await self._completed_sampler_export(export)
            if completed is not None:
                return FutureResolution(
                    request_id,
                    FutureResolutionStatus.COMPLETE,
                    result=completed,
                )
        placement = await self._placement(model_id)
        if placement is None:
            if await self.kv.get(session_closed_key(model.session_id)) is not None:
                return FutureResolution(
                    request_id,
                    FutureResolutionStatus.LOST,
                    error="session closed before producing a result",
                )
            if await self.kv.get(trainer_demand_key(model_id)) is None:
                return FutureResolution(
                    request_id,
                    FutureResolutionStatus.LOST,
                    error="model lost before producing a result",
                )
            return FutureResolution(request_id, FutureResolutionStatus.PENDING)
        try:
            instance = await self._live_instance(placement)
        except ModelLost:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.LOST,
                error="engine terminated before producing a result",
            )
        state = await self.engines.client(instance.instance_id).retrieve_future(
            request_id,
            timeout,
        )
        if state is None:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.LOST,
                error="engine does not know this request",
            )
        if state.status == FutureStatus.PENDING:
            return FutureResolution(request_id, FutureResolutionStatus.PENDING)
        if state.status == FutureStatus.COMPLETE:
            if export is not None:
                try:
                    receipt = await self._persist_sampler_export_result(
                        export,
                        state.result,
                    )
                    result = await self._finalize_sampler_export(
                        model,
                        export,
                        receipt.result,
                        receipt.completed_at,
                    )
                except (TypeError, ValueError) as exc:
                    return FutureResolution(
                        request_id,
                        FutureResolutionStatus.FAILED,
                        error=str(exc),
                    )
                return FutureResolution(
                    request_id,
                    FutureResolutionStatus.COMPLETE,
                    result=result,
                )
            result = state.result
            if isinstance(result, Mapping) and result.get("type") in {
                "save_weights",
                "load_weights",
            }:
                result = {**result, "path": self.tinker_path(str(result["path"]))}
            return FutureResolution(
                request_id,
                FutureResolutionStatus.COMPLETE,
                result=result,
            )
        return FutureResolution(
            request_id,
            FutureResolutionStatus.FAILED,
            error=state.error,
        )

    async def _sampler_export_submission(
        self,
        model_id: str,
        seq_id: int,
    ) -> SamplerExportSubmissionRecord | None:
        value = await self.kv.get(sampler_export_submission_key(model_id, seq_id))
        if value is None:
            return None
        return SamplerExportSubmissionRecord.model_validate(value)

    async def _completed_sampler_export(
        self,
        export: SamplerExportSubmissionRecord,
    ) -> dict[str, str] | None:
        if export.name is not None:
            path = self._sampler_model_path(export.model_id, export.name)
            artifact = await self._find_sampler_artifact(path)
            if artifact is not None:
                if (
                    artifact.model_path == path
                    and artifact.model_id == export.model_id
                    and artifact.export_seq_id == export.seq_id
                ):
                    self._check_expiry("sampler artifact", path, artifact.expires_at)
                    if self.write_sampler_artifact is not None:
                        await self.write_sampler_artifact(artifact)
                    return {"type": "save_weights_for_sampler", "path": path}
        else:
            assert export.sampling_session_seq_id is not None
            model = await self.get_model(export.model_id)
            sampling_session_id = self._sampling_session_id(
                model.session_id,
                export.sampling_session_seq_id,
            )
            value = await self.kv.get(sampling_session_key(sampling_session_id))
            if value is not None:
                session = SamplingSessionRecord.model_validate(value)
                if (
                    session.model_id == export.model_id
                    and session.export_seq_id == export.seq_id
                ):
                    await self._ensure_sampling_pool(session)
                    return {
                        "type": "save_weights_for_sampler",
                        "sampling_session_id": sampling_session_id,
                    }
        value = await self.kv.get(
            sampler_export_result_key(export.model_id, export.seq_id)
        )
        if value is None:
            return None
        receipt = SamplerExportResultRecord.model_validate(value)
        if receipt.model_id != export.model_id or receipt.seq_id != export.seq_id:
            return None
        model = await self.get_model(export.model_id)
        return await self._finalize_sampler_export(
            model,
            export,
            receipt.result,
            receipt.completed_at,
        )

    async def _persist_sampler_export_result(
        self,
        export: SamplerExportSubmissionRecord,
        result: object,
    ) -> SamplerExportResultRecord:
        if not isinstance(result, Mapping):
            raise TypeError("save_weights_for_sampler returned no publish version")
        receipt = SamplerExportResultRecord(
            model_id=export.model_id,
            seq_id=export.seq_id,
            result=dict(result),
            completed_at=self.clock(),
        )
        inserted = await self.kv.put_if_absent(
            sampler_export_result_key(export.model_id, export.seq_id),
            receipt.model_dump(mode="json"),
        )
        stored = SamplerExportResultRecord.model_validate(inserted.value)
        if (
            stored.model_id != export.model_id
            or stored.seq_id != export.seq_id
            or stored.result != receipt.result
        ):
            raise SequenceConflict(export.model_id, export.seq_id)
        return stored

    async def _finalize_sampler_export(
        self,
        model: ModelRecord,
        export: SamplerExportSubmissionRecord,
        result: object,
        completed_at: float,
    ) -> dict[str, str]:
        if not isinstance(result, Mapping):
            raise TypeError("save_weights_for_sampler returned no publish version")
        publish_version = result.get("publish_version")
        if (
            isinstance(publish_version, bool)
            or not isinstance(publish_version, int)
            or publish_version < 0
        ):
            raise ValueError(
                "save_weights_for_sampler returned an invalid publish version"
            )
        base_model = self._model_base_model(model)
        expires_at = (
            completed_at + export.ttl_seconds
            if export.ttl_seconds is not None
            else None
        )
        if export.name is not None:
            self._check_expiry(
                "sampler artifact",
                self._sampler_model_path(model.model_id, export.name),
                expires_at,
            )
        else:
            assert export.sampling_session_seq_id is not None
            self._check_expiry(
                "sampling session",
                self._sampling_session_id(
                    model.session_id, export.sampling_session_seq_id
                ),
                expires_at,
            )
            await self._open_session(model.session_id)
        latest_path = self._sampler_model_path(model.model_id, "latest")
        latest_version_path = self._latest_sampler_model_path(
            model.model_id,
            publish_version,
        )

        telemetry_tags = experiment_tags((model.spec or {}).get("user_metadata"))
        latest = SamplerArtifactRecord(
            telemetry_tags=telemetry_tags,
            model_path=latest_path,
            model_id=model.model_id,
            export_seq_id=export.seq_id,
            base_model=base_model,
            engine_definition_id=model.engine_definition_id,
            owner=self.owner,
            publish_version=publish_version,
            created_at=completed_at,
        )
        await self.kv.put(
            sampler_artifact_key(latest_path),
            latest.model_dump(mode="json"),
        )
        versioned_latest = latest.model_copy(update={"model_path": latest_version_path})
        inserted = await self.kv.put_if_absent(
            sampler_artifact_key(latest_version_path),
            versioned_latest.model_dump(mode="json"),
        )
        stored_latest = SamplerArtifactRecord.model_validate(inserted.value)
        if stored_latest.model_copy(
            update={"export_seq_id": export.seq_id, "created_at": completed_at}
        ).model_dump(exclude={"telemetry_tags"}) != versioned_latest.model_dump(
            exclude={"telemetry_tags"}
        ):
            raise SequenceConflict(model.model_id, export.seq_id)
        if export.name is not None:
            await self.record_model_owner(model.model_id)
            model_path = self._sampler_model_path(model.model_id, export.name)
            artifact = SamplerArtifactRecord(
                telemetry_tags=telemetry_tags,
                model_path=model_path,
                model_id=model.model_id,
                export_seq_id=export.seq_id,
                base_model=base_model,
                engine_definition_id=model.engine_definition_id,
                owner=self.owner,
                publish_version=publish_version,
                created_at=completed_at,
                expires_at=expires_at,
            )
            key = sampler_artifact_key(model_path)
            if self.write_sampler_artifact is None:
                inserted = await self.kv.put_if_absent(
                    key, artifact.model_dump(mode="json")
                )
                value = inserted.value
            else:
                # Legacy Dict entries still reserve their immutable names.
                value = await self.kv.get(key)
            if value is not None and SamplerArtifactRecord.model_validate(
                value
            ).model_dump(exclude={"telemetry_tags"}) != artifact.model_dump(
                exclude={"telemetry_tags"}
            ):
                raise SequenceConflict(model.model_id, export.seq_id)
            if self.write_sampler_artifact is not None:
                await self.write_sampler_artifact(artifact)
            return {
                "type": "save_weights_for_sampler",
                "path": model_path,
            }
        assert export.sampling_session_seq_id is not None
        sampling_session_id = self._sampling_session_id(
            model.session_id,
            export.sampling_session_seq_id,
        )
        session = SamplingSessionRecord(
            telemetry_tags=telemetry_tags,
            sampling_session_id=sampling_session_id,
            session_id=model.session_id,
            sampling_session_seq_id=export.sampling_session_seq_id,
            base_model=base_model,
            engine_definition_id=model.engine_definition_id,
            model_path=latest_version_path,
            model_id=model.model_id,
            publish_version=publish_version,
            latest=True,
            export_seq_id=export.seq_id,
            expires_at=expires_at,
            created_at=completed_at,
        )
        inserted = await self.kv.put_if_absent(
            sampling_session_key(sampling_session_id),
            session.model_dump(mode="json"),
        )
        if SamplingSessionRecord.model_validate(inserted.value).model_dump(
            exclude={"telemetry_tags"}
        ) != session.model_dump(exclude={"telemetry_tags"}):
            raise SequenceConflict(
                model.session_id,
                export.sampling_session_seq_id,
            )
        await self._ensure_sampling_pool(session)
        return {
            "type": "save_weights_for_sampler",
            "sampling_session_id": sampling_session_id,
        }

    async def _retrieve_sample(
        self,
        request_id: str,
        sampling_session_id: str,
        seq_id: int,
        timeout: float,
    ) -> FutureResolution:
        session = await self.get_sampling_session(sampling_session_id)
        value = await self._sampling_task_store(session.session_id).get(
            sample_task_key(sampling_session_id, seq_id)
        )
        if value is None:
            raise RecordNotFound("future", request_id)
        record = SampleTaskRecord.model_validate(value)
        if record.request_id != request_id:
            raise RecordNotFound("future", request_id)
        if record.task_id is None:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.PENDING,
                reason=await self._sampler_starting(session, record),
            )
        if self.sampling_tasks is None:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.RETRYABLE,
                error="sampling task platform is unavailable",
            )
        state = await self.sampling_tasks.retrieve(record.task_id, timeout)
        if state is None:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.RETRYABLE,
                error="sampling task was lost",
            )
        if state.status == SamplingTaskStatus.PENDING:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.PENDING,
                reason=await self._sampler_starting(session, record),
            )
        if state.status == SamplingTaskStatus.COMPLETE:
            await self._mark_sampler_warm(session)
            return FutureResolution(
                request_id,
                FutureResolutionStatus.COMPLETE,
                result=state.result,
            )
        return FutureResolution(
            request_id,
            FutureResolutionStatus.FAILED,
            error=state.error,
        )

    async def _sampler_starting(
        self, session: SamplingSessionRecord, record: SampleTaskRecord
    ) -> str | None:
        """Explain a slow sample while its pool hasn't recently completed one."""
        if session.model_id is None:
            try:
                downloading = await self._downloading(
                    session.engine_definition_id, session.base_model
                )
            except ValueError:
                downloading = None
            if downloading:
                return downloading
        waited = self.clock() - record.created_at
        if waited < STARTING_AFTER_S:
            return None
        key = sampler_pool_key(session)
        warm_at = self._sampler_warm_at.get(key)
        if warm_at is None or self.clock() - warm_at >= SAMPLER_WARM_FOR_S:
            value = await self.kv.get(key)
            if value is not None:
                warm_at = float(value["warm_at"])
                self._sampler_warm_at[key] = warm_at
        if warm_at is not None and self.clock() - warm_at < SAMPLER_WARM_FOR_S:
            return None
        return starting_reason("sampler", session.base_model, waited)

    async def _mark_sampler_warm(self, session: SamplingSessionRecord) -> None:
        key = sampler_pool_key(session)
        warm_at = self._sampler_warm_at.get(key)
        if warm_at is not None and self.clock() - warm_at < SAMPLER_WARM_REFRESH_S:
            return
        self._sampler_warm_at[key] = self.clock()
        await self.kv.put(key, {"warm_at": self.clock()})

    async def _trainer_starting(self, model: ModelRecord) -> str | None:
        """Explain a slow creation while no trainer for its definition is running."""
        base_model = str(model.spec.get("base_model") or model.engine_definition_id)
        downloading = await self._downloading(model.engine_definition_id, base_model)
        if downloading:
            return downloading
        waited = self.clock() - model.created_at
        if waited < STARTING_AFTER_S:
            return None
        try:
            active = await self.engines.active_instances(model.engine_definition_id)
        except Exception:
            return None
        if any(instance.state == "running" for instance in active):
            return None
        if gpus := await self._trainer_gpu_wait(model.engine_definition_id):
            return gpu_capacity_reason("trainer", base_model, gpus, waited)
        return starting_reason("trainer", base_model, waited)

    async def _trainer_gpu_wait(self, definition_id: str) -> str | None:
        if self.trainer_gpu_wait is None:
            return None
        try:
            return await self.trainer_gpu_wait(definition_id)
        except Exception:
            logging.getLogger(__name__).exception("trainer GPU wait %s", definition_id)
            return None

    async def _downloading(self, definition_id: str | None, model: str) -> str | None:
        if self.downloading_weights is None or definition_id is None:
            return None
        started = await self.downloading_weights(definition_id)
        if started is None:
            return None
        return downloading_reason(model, self.clock() - started)

    def _sampling_task_store(self, session_id: str) -> KeyValueStore:
        if self.sampling_task_stores is None:
            return self.kv
        return self.sampling_task_stores.for_session(session_id)

    async def _retrieve_creation(
        self,
        request_id: str,
        model: ModelRecord,
        timeout: float = 0.0,
    ) -> FutureResolution:
        try:
            placement = await self._place(model)
            if placement is None and self.creation_error is not None:
                error = await self.creation_error(model.engine_definition_id)
                if error:
                    raise ValueError(error)
            reason = (
                None if placement is not None else await self._trainer_starting(model)
            )
        except ModelLost:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.LOST,
                error="model lost before producing a result",
            )
        except TrainerSlotsBusy as busy:
            await asyncio.sleep(min(timeout, SLOT_WAIT_RETRY_AFTER_S))
            return self._waiting_for_slot(request_id, model, busy)
        except ValueError as exc:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.FAILED,
                error=str(exc),
                category="user",
            )
        if placement is None:
            await self._record_slot_wait(model, start=False)
            return FutureResolution(
                request_id, FutureResolutionStatus.PENDING, reason=reason
            )
        try:
            await self._live_instance(placement)
        except ModelLost:
            return FutureResolution(
                request_id,
                FutureResolutionStatus.LOST,
                error="engine terminated before producing a result",
            )
        return FutureResolution(
            request_id,
            FutureResolutionStatus.COMPLETE,
            result={
                "type": (
                    "load_weights" if "checkpoint" in model.spec else "create_model"
                ),
                "model_id": model.model_id,
            },
        )

    def _waiting_for_slot(
        self, request_id: str, model: ModelRecord, busy: TrainerSlotsBusy
    ) -> FutureResolution:
        base_model = str(model.spec.get("base_model") or model.engine_definition_id)
        return FutureResolution(
            request_id,
            FutureResolutionStatus.PENDING,
            reason=trainer_slot_reason(base_model, busy.position, busy.waited),
            queue_state="paused_capacity",
        )

    async def _record_slot_wait(self, model: ModelRecord, start: bool = True) -> float:
        """Mark a slot waiter as still polling; start its wait unless start=False."""
        key = trainer_slot_wait_key(model.model_id)
        now = self.clock()
        record = await self.kv.get(key)
        if record is None:
            if not start:
                return 0.0
            record = {"model_id": model.model_id, "since": now, "polled_at": now}
            await self.kv.put(key, record)
        elif now - float(record["polled_at"]) >= SLOT_WAIT_POLL_REFRESH_S:
            record = {**record, "polled_at": now}  # ty: ignore[invalid-argument-type]
            waited = now - float(record["since"])
            if waited >= SLOT_WAIT_WARN_AFTER_S and not record.get("warned"):
                logging.getLogger(__name__).warning(
                    "model %s has waited %s for a trainer slot on %s",
                    model.model_id,
                    _elapsed(waited),
                    model.engine_definition_id,
                )
                record["warned"] = True
            await self.kv.put(key, record)
        return now - float(record["since"])

    async def _place_in_line(self, model: ModelRecord) -> tuple[int, int] | None:
        """Live waiters created before this model, and free trainer slots."""
        slots = self.trainer_slots(model.engine_definition_id)
        if slots is None:
            return None
        try:
            _, view = await self._queue.get()
        except Exception:
            logging.getLogger(__name__).exception("read trainer queue")
            return None
        mine = (model.created_at, model.model_id)
        ahead = sum(
            (waiter.created_at, waiter.model_id) < mine
            and waiter.polled_at is not None
            and self.clock() - waiter.polled_at < WAITER_POLLED_WITHIN_S
            for waiter in view.waiting.get(model.engine_definition_id, [])
        )
        return ahead, view.free_slots(model.engine_definition_id, slots)

    async def _forget_demand(self, model_id: str) -> None:
        await self.kv.delete(trainer_demand_key(model_id))
        await self.kv.delete(trainer_slot_wait_key(model_id))

    async def _lost(self, model_id: str) -> bool:
        return await self.kv.get(trainer_demand_key(model_id)) is None

    async def _place(self, model: ModelRecord) -> PlacementRecord | None:
        value = await self.kv.get(placement_key(model.model_id))
        if value is not None:
            return PlacementRecord.model_validate(value)
        if await self._lost(model.model_id):
            raise ModelLost(model.model_id)
        claim_key = placement_claim_key(model.model_id)
        claim = {"token": uuid.uuid4().hex, "created_at": self.clock()}
        inserted_claim = await self.kv.put_if_absent(claim_key, claim)
        if not inserted_claim.created:
            value = inserted_claim.value
            if (
                isinstance(value, dict)
                and self.clock() - float(value.get("created_at", 0)) >= 60
            ):
                await self.kv.delete(claim_key)
            return None
        try:
            return await self._place_claimed(model)
        finally:
            if await self.kv.get(claim_key) == claim:
                await self.kv.delete(claim_key)

    async def _place_claimed(self, model: ModelRecord) -> PlacementRecord | None:
        definition_id = model.engine_definition_id
        try:
            active = await self.engines.active_instances(definition_id)
            instances = [instance for instance in active if instance.state == "running"]
            if not active:
                if self.trainer_autoscaling(definition_id):
                    if self.reconcile_trainers is not None:
                        await self.reconcile_trainers(definition_id)
                    return None
                instance = await self.engines.ensure_instance(definition_id)
                instances = [instance] if instance.state == "running" else []
            instances.sort(
                key=lambda instance: hashlib.sha256(
                    f"{model.model_id}\0{instance.instance_id}".encode()
                ).digest(),
                reverse=True,
            )
        except Exception:
            logging.getLogger(__name__).exception(
                "list placement candidates for %s",
                model.model_id,
            )
            return None
        accepted_instance = None
        # A starting trainer can finish booting before reconcile_trainers looks.
        all_instances_full = bool(instances) and all(
            instance.state == "running" for instance in active
        )
        # Skip the queue read until this frontend has seen a backlog.
        known = self._queue.latest
        line = None
        if instances and known and known[1].waiting.get(definition_id):
            line = await self._place_in_line(model)
        ahead, free = line or (0, 0)
        held_back = ahead > 0 and ahead >= free
        for instance in [] if held_back else instances:
            try:
                accepted = await self.engines.client(instance.instance_id).accept_model(
                    model.model_id, model.spec
                )
            except ValueError:
                raise
            except Exception:
                logging.getLogger(__name__).exception(
                    "place %s on %s",
                    model.model_id,
                    instance.instance_id,
                )
                all_instances_full = False
                continue
            if accepted:
                accepted_instance = instance
                break
        has_capacity = None
        if accepted_instance is None and self.reconcile_trainers is not None:
            has_capacity = await self.reconcile_trainers(definition_id)
            if self.trainer_autoscaling(definition_id) and has_capacity:
                return None
        if (
            accepted_instance is None
            and self.session_idle_timeout is not None
            and not held_back
        ):
            for instance in instances:
                reclaimed = await self._reclaim_idle_models(
                    instance.instance_id,
                    self.session_idle_timeout,
                )
                if not reclaimed:
                    continue
                try:
                    accepted = await self.engines.client(
                        instance.instance_id
                    ).accept_model(model.model_id, model.spec)
                except ValueError:
                    raise
                except Exception:
                    logging.getLogger(__name__).exception(
                        "place %s after reclaim",
                        model.model_id,
                    )
                    all_instances_full = False
                    continue
                if accepted:
                    accepted_instance = instance
                    break
        if accepted_instance is None:
            if (
                self.trainer_autoscaling(definition_id)
                and has_capacity is False
                and all_instances_full
            ):
                waited = await self._record_slot_wait(model)
                line = await self._place_in_line(model)
                raise TrainerSlotsBusy(line[0] + 1 if line else None, waited)
            return None
        record = PlacementRecord(
            model_id=model.model_id,
            engine_definition_id=definition_id,
            engine_instance_id=accepted_instance.instance_id,
            placed_at=self.clock(),
            engine_boot_id=accepted_instance.boot_id,
        )
        inserted = await self.kv.put_if_absent(
            placement_key(model.model_id),
            record.model_dump(mode="json"),
        )
        if inserted.created:
            await self.kv.delete(trainer_slot_wait_key(model.model_id))
            await record_queue_event(
                self.kv,
                "placed",
                model.model_id,
                definition_id,
                record.placed_at,
                wait_s=record.placed_at - model.created_at,
            )
        placement = PlacementRecord.model_validate(inserted.value)
        if placement.engine_instance_id != accepted_instance.instance_id:
            try:
                await self.engines.client(accepted_instance.instance_id).unload_model(
                    model.model_id
                )
            except Exception:
                logging.getLogger(__name__).exception(
                    "release duplicate placement %s from %s",
                    model.model_id,
                    accepted_instance.instance_id,
                )
        return placement

    async def _reclaim_idle_models(
        self,
        instance_id: str,
        idle_timeout: float,
    ) -> tuple[str, ...]:
        client = self.engines.client(instance_id)
        try:
            model_ids = await client.model_ids()
        except Exception:
            logging.getLogger(__name__).exception("list models on %s", instance_id)
            return ()
        cutoff = self.clock() - idle_timeout
        reclaimed = []
        for model_id in model_ids:
            value = await self.kv.get(model_key(model_id))
            incumbent = None if value is None else ModelRecord.model_validate(value)
            if incumbent is not None:
                closed = await self.kv.get(session_closed_key(incumbent.session_id))
                last_seen = await self.kv.get(
                    session_last_seen_key(incumbent.session_id)
                )
                seen_at = (
                    SessionLastSeenRecord.model_validate(last_seen).seen_at
                    if last_seen is not None
                    else 0.0
                )
                if closed is None and seen_at > cutoff:
                    continue
                if closed is None:
                    await self.kv.put_if_absent(
                        session_closed_key(incumbent.session_id),
                        SessionClosedRecord(
                            session_id=incumbent.session_id,
                            reason="idle model reclaimed for waiting session",
                            closed_at=self.clock(),
                        ).model_dump(mode="json"),
                    )
            try:
                await client.unload_model(model_id)
            except Exception:
                logging.getLogger(__name__).exception(
                    "reclaim model %s from %s",
                    model_id,
                    instance_id,
                )
                continue
            if incumbent is None:
                await self.kv.delete(placement_key(model_id))
            else:
                await self._release_placement(model_id, incumbent.engine_definition_id)
            # Its session is closed, so it no longer waits for a slot.
            await self._forget_demand(model_id)
            reclaimed.append(model_id)
        return tuple(reclaimed)

    async def sweep_idle_sessions(self, idle_timeout: float) -> tuple[str, ...]:
        cutoff = self.clock() - idle_timeout
        session_items = await self.kv.list_items(
            "session:",
            "session_last_seen:",
            "session_closed:",
        )
        model_items = await self.kv.list_items(
            "model:",
            "model_creation:",
            "placement:",
        )
        sessions: list[str] = []
        user_metadata: dict[str, dict[str, str] | None] = {}
        last_seen: dict[str, float] = {}
        closed_sessions: set[str] = set()
        for key, value in session_items:
            if key.startswith("session_last_seen:"):
                record = SessionLastSeenRecord.model_validate(value)
                last_seen[record.session_id] = record.seen_at
            elif key.startswith("session_closed:"):
                closed_sessions.add(
                    SessionClosedRecord.model_validate(value).session_id
                )
            elif key.startswith("session:"):
                session = SessionRecord.model_validate(value)
                sessions.append(session.session_id)
                user_metadata[session.session_id] = session.user_metadata

        models_by_session: dict[str, list[ModelRecord]] = defaultdict(list)
        creations_by_session: dict[str, list[str]] = defaultdict(list)
        placed: set[str] = set()
        for key, value in model_items:
            if key.startswith("model_creation:"):
                creation = ModelCreationRecord.model_validate(value)
                creations_by_session[creation.session_id].append(key)
            elif key.startswith("placement:"):
                placed.add(PlacementRecord.model_validate(value).model_id)
            elif key.startswith("model:"):
                model = ModelRecord.model_validate(value)
                models_by_session[model.session_id].append(model)

        closed: list[str] = []
        for session_id in sessions:
            if session_id in closed_sessions:
                continue
            if last_seen.get(session_id, 0.0) > cutoff:
                continue
            await self.kv.put_if_absent(
                session_closed_key(session_id),
                SessionClosedRecord(
                    session_id=session_id,
                    reason="idle timeout",
                    closed_at=self.clock(),
                ).model_dump(mode="json"),
            )
            closed_sessions.add(session_id)
            closed.append(session_id)

        for session_id in closed_sessions:
            for model in models_by_session[session_id]:
                if model.model_id not in placed:
                    continue
                await self._unload_quietly(model.model_id)
                if await self.kv.get(placement_key(model.model_id)) is None:
                    placed.discard(model.model_id)

        for session_id in closed_sessions:
            models = models_by_session[session_id]
            if any(model.model_id in placed for model in models):
                continue
            # The session's record is the last copy of its labels.
            if self.usage is not None and not await asyncio.wrap_future(
                self.usage.put_session(session_id, user_metadata.get(session_id))
            ):
                continue
            if self.sampling_task_stores is not None:
                await self.sampling_task_stores.delete_session(session_id)
            for model in models:
                await self.kv.delete(model_key(model.model_id))
                await self._forget_demand(model.model_id)
            for key in creations_by_session[session_id]:
                await self.kv.delete(key)
            await self.kv.delete(session_last_seen_key(session_id))
            await self.kv.delete(session_key(session_id))
            await self.kv.delete(session_closed_key(session_id))

        return tuple(closed)

    async def sweep_idle_models(self, idle_timeout: float) -> tuple[str, ...]:
        reclaimed = []
        for instance in await self.engines.list_instances():
            if instance.state != "running":
                continue
            reclaimed.extend(
                await self._reclaim_idle_models(
                    instance.instance_id,
                    idle_timeout,
                )
            )
        return tuple(reclaimed)

    async def sweep_idle_engines(self) -> tuple[str, ...]:
        items = await self.kv.list_items("trainer_demand:", "placement:")
        placed = {
            PlacementRecord.model_validate(value).model_id
            for key, value in items
            if key.startswith("placement:")
        }
        demanded = {
            str(value["definition_id"])
            for key, value in items
            if key.startswith("trainer_demand:") and value["model_id"] not in placed
        }
        stopped: list[str] = []
        for instance in await self.engines.list_instances():
            if instance.terminal:
                await self.engines.stop_instance(instance.instance_id)
                continue
            if (
                instance.state not in {"running", "draining"}
                or instance.definition_id in demanded
            ):
                continue
            try:
                acknowledged = await self.engines.client(
                    instance.instance_id
                ).shutdown_if_idle()
            except Exception:
                logging.getLogger(__name__).exception(
                    "shutdown %s", instance.instance_id
                )
                continue
            if not acknowledged:
                continue
            await self.engines.stop_instance(instance.instance_id)
            stopped.append(instance.instance_id)
        return tuple(stopped)

    async def _unload_session_models(self, session_id: str) -> None:
        definitions = set()
        for _, value in await self.kv.list_items("model:"):
            model = ModelRecord.model_validate(value)
            if model.session_id == session_id:
                definitions.add(model.engine_definition_id)
                await self._unload_quietly(model.model_id)
        for definition_id in definitions:
            if self.reconcile_trainers is not None:
                await self.reconcile_trainers(definition_id)

    async def _unload_quietly(self, model_id: str) -> None:
        try:
            await self._unload_model(model_id)
        except Exception:
            logging.getLogger(__name__).exception("unload %s", model_id)

    async def _touch_session(self, session_id: str) -> SessionLastSeenRecord:
        await self._open_session(session_id)
        return await self._share_session_touch(session_id)

    async def _share_session_touch(self, session_id: str) -> SessionLastSeenRecord:
        # Only share a write that is still in flight; each caller checks the
        # session first. No TTL or stale authorization result is cached.
        pending = self._session_touches.get(session_id)
        if pending is None or pending.done():
            pending = asyncio.create_task(self._write_session_touch(session_id))
            self._session_touches[session_id] = pending
        return await asyncio.shield(pending)

    async def _write_session_touch(self, session_id: str) -> SessionLastSeenRecord:
        try:
            last_seen = SessionLastSeenRecord(
                session_id=session_id, seen_at=self.clock()
            )
            await self.kv.put(
                session_last_seen_key(session_id), last_seen.model_dump(mode="json")
            )
            return last_seen
        finally:
            self._session_touches.pop(session_id, None)

    async def _open_session(self, session_id: str) -> SessionRecord:
        closed, value = await asyncio.gather(
            self.kv.get(session_closed_key(session_id)),
            self.kv.get(session_key(session_id)),
        )
        if closed is not None:
            raise RecordUnavailable("session", session_id, "closed")
        if value is None:
            raise RecordNotFound("session", session_id)
        return SessionRecord.model_validate(value)

    async def get_model(self, model_id: str) -> ModelRecord:
        value = await self.kv.get(model_key(model_id))
        if value is None:
            raise RecordNotFound("model", model_id)
        return ModelRecord.model_validate(value)

    async def _placement(self, model_id: str) -> PlacementRecord | None:
        value = await self.kv.get(placement_key(model_id))
        if value is None:
            return None
        return PlacementRecord.model_validate(value)

    async def _live_instance(self, placement: PlacementRecord) -> EngineInstance:
        instance = await self.engines.get_instance(placement.engine_instance_id)
        if (
            instance is None
            or instance.terminal
            or placement.engine_boot_id not in ("", instance.boot_id)
        ):
            await self.kv.delete(placement_key(placement.model_id))
            await self._forget_demand(placement.model_id)
            raise ModelLost(placement.model_id)
        return instance

    async def _release_placement(self, model_id: str, definition_id: str) -> None:
        await asyncio.gather(
            self.kv.delete(placement_key(model_id)),
            record_queue_event(
                self.kv, "released", model_id, definition_id, self.clock()
            ),
        )

    def _model_id(self, session_id: str, model_seq_id: int) -> str:
        digest = hashlib.sha256(f"{session_id}\0{model_seq_id}".encode())
        return digest.hexdigest()[:32]

    def _sampling_session_id(self, session_id: str, seq_id: int) -> str:
        digest = hashlib.sha256(f"sample\0{session_id}\0{seq_id}".encode())
        return f"sample-{digest.hexdigest()[:32]}"

    def _sampler_model_path(self, model_id: str, name: str) -> str:
        training_run_id = model_id if ":train:" in model_id else f"{model_id}:train:0"
        return f"tinker://{training_run_id}/sampler_weights/{name}"

    def _latest_sampler_model_path(self, model_id: str, version: int) -> str:
        return self._sampler_model_path(model_id, f"latest/{version:06d}")

    def _is_latest_sampler_path(self, model_path: str) -> bool:
        marker = "/sampler_weights/latest"
        _, found, suffix = model_path.partition(marker)
        return bool(found) and (
            suffix == ""
            or (
                suffix.startswith("/")
                and suffix[1:].isdigit()
                and "/" not in suffix[1:]
            )
        )

    def _model_base_model(self, model: ModelRecord) -> str:
        base_model = model.spec.get("base_model")
        if not isinstance(base_model, str) or not base_model:
            raise RecordUnavailable("model", model.model_id, "missing base model")
        return base_model
