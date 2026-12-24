import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from tests.support import TinkerStubExecutor
from spindle.control_plane import ControlPlane, FutureResolutionStatus
from spindle.control_plane.keys import (
    sampler_artifact_key,
    sampler_export_result_key,
    sampler_export_submission_key,
    sampling_session_key,
)
from spindle.control_plane.records import SamplerExportResultRecord
from spindle.engine.api import OperationKind
from spindle.errors import RecordNotFound, RecordUnavailable, SequenceConflict
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
)
from spindle.providers.modal.sampler_storage import ModalSamplerStorage

BASE_MODEL = "Qwen/Qwen3-8B"
DEFINITION = "qwen3_8b"


class VersionedExecutor(TinkerStubExecutor):
    async def execute(
        self,
        model_id: str,
        kind: OperationKind,
        payload: object,
    ) -> object:
        if kind == OperationKind.SAVE_WEIGHTS_FOR_SAMPLER:
            return {"publish_version": 7}
        return await super().execute(model_id, kind, payload)


async def plane_with_model(clock=lambda: 100.0, parameterization="lora"):
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        LocalEnginePlatform(DEFINITION, VersionedExecutor),
        clock=clock,
    )
    session = await plane.create_session()
    creation = await plane.create_model(
        session_id=session.session_id,
        model_seq_id=0,
        definition_id=DEFINITION,
        spec={
            "base_model": BASE_MODEL,
            "parameterization": {"type": parameterization},
            "lora_config": {"rank": 8} if parameterization == "lora" else None,
        },
    )
    await plane.retrieve(creation.request_id)
    return plane, session.session_id, creation.model.model_id


def export_request(model_id: str, seq_id: int = 1, **updates) -> dict:
    request = {
        "type": "save_weights_for_sampler",
        "model_id": model_id,
        "seq_id": seq_id,
        "path": "checkpoint",
        "sampling_session_seq_id": None,
        "ttl_seconds": None,
    }
    request.update(updates)
    return request


def test_named_export_is_idempotent_and_resolves_exact_artifact() -> None:
    async def run() -> None:
        plane, session_id, model_id = await plane_with_model()
        request = export_request(model_id, ttl_seconds=60)
        request_id = await plane.submit_sampler_export(request)
        assert await plane.submit_sampler_export(request) == request_id
        # Servers that predate external exports reject unknown record fields.
        stored = await plane.kv.get(sampler_export_submission_key(model_id, 1))
        assert "external" not in stored

        resolution = await plane.retrieve(request_id, timeout=1.0)
        assert resolution.status == FutureResolutionStatus.COMPLETE
        model_path = f"tinker://{model_id}:train:0/sampler_weights/checkpoint"
        assert resolution.result == {
            "type": "save_weights_for_sampler",
            "path": model_path,
        }
        artifact = await plane.get_sampler_artifact(model_path)
        assert artifact.publish_version == 7
        assert artifact.model_path == model_path
        assert artifact.engine_definition_id == DEFINITION

        sampling = await plane.create_sampling_session(
            session_id=session_id,
            sampling_session_seq_id=0,
            model_path=model_path,
        )
        assert sampling.base_model == BASE_MODEL
        assert sampling.engine_definition_id == DEFINITION
        assert sampling.model_path == model_path
        assert sampling.publish_version == 7
        latest_path = f"tinker://{model_id}:train:0/sampler_weights/latest"
        latest = await plane.create_sampling_session(
            session_id=session_id,
            sampling_session_seq_id=1,
            model_path=latest_path,
        )
        assert latest.model_path == f"{latest_path}/000007"
        assert latest.latest
        assert latest.publish_version == 7
        legacy = sampling.model_dump(mode="json")
        legacy.pop("engine_definition_id")
        assert type(sampling).model_validate(legacy).engine_definition_id is None
        assert await plane.submit_sampler_export(request) == request_id
        assert (await plane.retrieve(request_id)).result == resolution.result

    asyncio.run(run())


def test_ephemeral_export_finalizes_deterministic_sampling_session() -> None:
    async def run() -> None:
        plane, session_id, model_id = await plane_with_model()
        request = export_request(
            model_id,
            path=None,
            sampling_session_seq_id=4,
        )
        request_id = await plane.submit_sampler_export(request)
        first = await plane.retrieve(request_id, timeout=1.0)
        second = await plane.retrieve(request_id)
        assert first == second
        assert first.status == FutureResolutionStatus.COMPLETE
        sampling_session_id = first.result["sampling_session_id"]
        session = await plane.get_sampling_session(sampling_session_id)
        assert session.session_id == session_id
        assert session.sampling_session_seq_id == 4
        assert session.model_id == model_id
        assert session.engine_definition_id == DEFINITION
        assert session.model_path == (
            f"tinker://{model_id}:train:0/sampler_weights/latest/000007"
        )
        assert session.latest
        assert session.publish_version == 7

    asyncio.run(run())


def test_ephemeral_export_retry_keeps_first_sampling_session_sequence() -> None:
    async def run() -> None:
        plane, session_id, model_id = await plane_with_model()
        first = export_request(
            model_id,
            path=None,
            sampling_session_seq_id=4,
        )
        retry = {**first, "sampling_session_seq_id": 5}

        request_id = await plane.submit_sampler_export(first)
        assert await plane.submit_sampler_export(retry) == request_id
        result = await plane.retrieve(request_id, timeout=1.0)
        session = await plane.get_sampling_session(result.result["sampling_session_id"])

        assert session.session_id == session_id
        assert session.sampling_session_seq_id == 4

    asyncio.run(run())


@pytest.mark.parametrize(
    ("parameterization", "kind", "latest"),
    [
        ("lora", "snapshot", False),
        ("lora", "inflight", True),
        ("lora", None, True),
        ("full", "snapshot", True),
    ],
)
def test_only_lora_snapshot_clients_are_fixed(
    parameterization: str, kind: str | None, latest: bool
) -> None:
    async def run() -> None:
        plane, session_id, model_id = await plane_with_model(
            parameterization=parameterization
        )
        request = export_request(
            model_id, path=None, sampling_session_seq_id=0, kind=kind
        )
        request_id = await plane.submit_sampler_export(request)
        # The SDK numbers the client again when it retries the save.
        retry = {**request, "sampling_session_seq_id": 1}
        assert await plane.submit_sampler_export(retry) == request_id
        stored = await plane.kv.get(sampler_export_submission_key(model_id, 1))
        assert ("fixed_weights" in stored) is not latest

        result = (await plane.retrieve(request_id, timeout=1.0)).result
        session = await plane.get_sampling_session(result["sampling_session_id"])
        assert (session.latest, session.publish_version) == (latest, 7)
        reopened = await plane.create_sampling_session(
            session_id=session_id,
            sampling_session_seq_id=2,
            model_path=session.model_path,
        )
        assert (reopened.latest, reopened.publish_version) == (latest, 7)

    asyncio.run(run())


def test_reopened_snapshots_of_the_same_weights_expire_independently() -> None:
    async def run() -> None:
        now = 100.0
        plane, session_id, model_id = await plane_with_model(lambda: now)

        async def save(seq: int, ttl: int) -> str:
            request = export_request(
                model_id,
                seq_id=seq,
                path=None,
                sampling_session_seq_id=seq,
                ttl_seconds=ttl,
                kind="snapshot",
            )
            result = await plane.retrieve(
                await plane.submit_sampler_export(request), timeout=1.0
            )
            session = await plane.get_sampling_session(
                result.result["sampling_session_id"]
            )
            assert session.model_path is not None
            return session.model_path

        short = await save(1, 10)
        long = await save(2, 20)
        now = 110.0
        with pytest.raises(RecordUnavailable, match="expired"):
            await plane.create_sampling_session(
                session_id=session_id, sampling_session_seq_id=3, model_path=short
            )
        reopened = await plane.create_sampling_session(
            session_id=session_id, sampling_session_seq_id=4, model_path=long
        )
        assert reopened.expires_at == 120.0
        assert reopened.publish_version == 7
        assert not reopened.latest

    asyncio.run(run())


def test_retry_cannot_turn_a_live_export_into_a_fixed_one() -> None:
    async def run() -> None:
        plane, _, model_id = await plane_with_model()
        live = export_request(model_id, path=None, sampling_session_seq_id=0)
        await plane.submit_sampler_export(live)
        with pytest.raises(SequenceConflict):
            await plane.submit_sampler_export({**live, "kind": "snapshot"})

    asyncio.run(run())


def test_export_validation_expiry_and_conflicts() -> None:
    async def run() -> None:
        now = 100.0
        plane, session_id, model_id = await plane_with_model(lambda: now)
        for request in (
            export_request(model_id, path=""),
            export_request(model_id, path="bad/name"),
            export_request(model_id, ttl_seconds=0),
            export_request(model_id, ttl_seconds=1.5),
            export_request(model_id, path=None),
            export_request(model_id, sampling_session_seq_id=0),
        ):
            with pytest.raises(ValueError):
                await plane.submit_sampler_export(request)

        request = export_request(model_id, ttl_seconds=10)
        request_id = await plane.submit_sampler_export(request)
        result = await plane.retrieve(request_id, timeout=1.0)
        model_path = result.result["path"]
        with pytest.raises(SequenceConflict):
            await plane.submit_sampler_export(export_request(model_id, ttl_seconds=11))
        with pytest.raises(RecordNotFound):
            await plane.get_sampler_artifact(model_path + "-other")

        now = 110.0
        with pytest.raises(RecordUnavailable):
            await plane.get_sampler_artifact(model_path)
        with pytest.raises(RecordUnavailable):
            await plane.create_sampling_session(
                session_id=session_id,
                sampling_session_seq_id=0,
                model_path=model_path,
            )

    asyncio.run(run())


def test_named_artifact_cannot_be_replaced_by_another_sequence() -> None:
    async def run() -> None:
        plane, _, model_id = await plane_with_model()
        first = await plane.submit_sampler_export(export_request(model_id))
        await plane.retrieve(first, timeout=1.0)
        second = await plane.submit_sampler_export(export_request(model_id, seq_id=2))
        with pytest.raises(SequenceConflict):
            await plane.retrieve(second, timeout=1.0)

    asyncio.run(run())


def test_ttl_starts_at_completion_and_propagates_to_session() -> None:
    async def run() -> None:
        now = 100.0
        plane, session_id, model_id = await plane_with_model(lambda: now)
        request_id = await plane.submit_sampler_export(
            export_request(model_id, ttl_seconds=10)
        )
        now = 200.0
        result = await plane.retrieve(request_id, timeout=1.0)
        session = await plane.create_sampling_session(
            session_id=session_id,
            sampling_session_seq_id=0,
            model_path=result.result["path"],
        )
        assert session.expires_at == 210.0

        now = 210.0
        with pytest.raises(RecordUnavailable):
            await plane.get_sampling_session(session.sampling_session_id)
        with pytest.raises(RecordUnavailable):
            await plane.create_sampling_session(
                session_id=session_id,
                sampling_session_seq_id=0,
                model_path=result.result["path"],
            )
        assert (
            await plane.kv.get(sampler_artifact_key(result.result["path"])) is not None
        )
        assert (
            await plane.kv.get(sampling_session_key(session.sampling_session_id))
            is not None
        )

    asyncio.run(run())


@pytest.mark.parametrize("missing_record", [False, True])
def test_expired_creation_retry_never_ensures_pool(missing_record) -> None:
    async def run() -> None:
        now = 100.0
        plane, session_id, model_id = await plane_with_model(lambda: now)
        request_id = await plane.submit_sampler_export(
            export_request(model_id, ttl_seconds=10)
        )
        result = await plane.retrieve(request_id, timeout=1.0)
        kwargs = dict(
            session_id=session_id,
            sampling_session_seq_id=0,
            model_path=result.result["path"],
        )
        session = await plane.create_sampling_session(**kwargs)
        if missing_record:
            await plane.kv.delete(sampling_session_key(session.sampling_session_id))

        async def unexpected_pool(_):
            pytest.fail("expired creation must not ensure a pool")

        plane.ensure_sampling_pool = unexpected_pool
        now = 110.0
        with pytest.raises(RecordUnavailable, match="expired"):
            await plane.create_sampling_session(**kwargs)
        if missing_record:
            assert (
                await plane.kv.get(sampling_session_key(session.sampling_session_id))
                is None
            )

    asyncio.run(run())


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("missing_record", [False, True])
def test_expired_export_retry_never_ensures_pool(named, missing_record) -> None:
    async def run() -> None:
        now = 100.0
        plane, _, model_id = await plane_with_model(lambda: now)
        request = export_request(
            model_id,
            path="checkpoint" if named else None,
            sampling_session_seq_id=None if named else 0,
            ttl_seconds=10,
        )
        request_id = await plane.submit_sampler_export(request)
        result = await plane.retrieve(request_id, timeout=1.0)
        key = (
            sampler_artifact_key(result.result["path"])
            if named
            else sampling_session_key(result.result["sampling_session_id"])
        )
        if missing_record:
            await plane.kv.delete(key)

        async def unexpected_pool(_):
            pytest.fail("expired export must not ensure a pool")

        plane.ensure_sampling_pool = unexpected_pool
        now = 110.0
        with pytest.raises(RecordUnavailable, match="expired"):
            await plane.retrieve(request_id, timeout=1.0)
        if missing_record:
            assert await plane.kv.get(key) is None

    asyncio.run(run())


@pytest.mark.parametrize("missing_record", [False, True])
def test_closed_parent_export_retry_never_ensures_pool(missing_record) -> None:
    async def run() -> None:
        plane, session_id, model_id = await plane_with_model()
        request_id = await plane.submit_sampler_export(
            export_request(model_id, path=None, sampling_session_seq_id=0)
        )
        result = await plane.retrieve(request_id, timeout=1.0)
        key = sampling_session_key(result.result["sampling_session_id"])
        if missing_record:
            await plane.kv.delete(key)
        await plane.close_session(session_id, "done")

        async def unexpected_pool(_):
            pytest.fail("closed parent must not ensure a pool")

        plane.ensure_sampling_pool = unexpected_pool
        with pytest.raises(RecordUnavailable, match="closed"):
            await plane.retrieve(request_id, timeout=1.0)
        if missing_record:
            assert await plane.kv.get(key) is None

    asyncio.run(run())


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("expired", [False, True])
def test_named_artifact_remains_reserved(
    tmp_path: Path, persistent: bool, expired: bool
) -> None:
    async def run() -> None:
        now = 100.0
        plane, _, model_id = await plane_with_model(lambda: now)
        storage = ModalSamplerStorage(Mock(), str(tmp_path))
        if persistent:
            plane.read_sampler_artifact = storage.read
            plane.write_sampler_artifact = storage.write
        request_id = await plane.submit_sampler_export(
            export_request(model_id, ttl_seconds=10)
        )
        result = await plane.retrieve(request_id, timeout=1.0)
        key = sampler_artifact_key(result.result["path"])
        original = await plane.kv.get(key)
        saved = await plane.get_sampler_artifact(result.result["path"])
        now = 110.0 if expired else 100.0
        await plane.submit_sampler_export(export_request(model_id, seq_id=2))
        export = await plane._sampler_export_submission(model_id, 2)
        assert export is not None
        with pytest.raises(SequenceConflict):
            await plane._finalize_sampler_export(
                await plane.get_model(model_id), export, {"publish_version": 8}, now
            )
        assert await plane.kv.get(key) == original
        if persistent:
            assert original is None
            assert await storage.read(saved.model_path) == saved

    asyncio.run(run())


def test_ephemeral_session_id_cannot_resolve_another_export() -> None:
    async def run() -> None:
        plane, _, model_id = await plane_with_model()
        first = export_request(
            model_id,
            path=None,
            sampling_session_seq_id=4,
        )
        await plane.retrieve(
            await plane.submit_sampler_export(first),
            timeout=1.0,
        )
        second = export_request(
            model_id,
            seq_id=2,
            path=None,
            sampling_session_seq_id=4,
        )
        request_id = await plane.submit_sampler_export(second)
        with pytest.raises(SequenceConflict):
            await plane.retrieve(request_id, timeout=1.0)

    asyncio.run(run())


def test_durable_export_result_finalizes_without_engine_future() -> None:
    async def run() -> None:
        plane, _, model_id = await plane_with_model()
        request = export_request(model_id)
        request_id = await plane.submit_sampler_export(request)
        receipt = SamplerExportResultRecord(
            model_id=model_id,
            seq_id=1,
            result={"publish_version": 7},
            completed_at=123.0,
        )
        await plane.kv.put(
            sampler_export_result_key(model_id, 1),
            receipt.model_dump(mode="json"),
        )

        result = await plane.retrieve(request_id)
        assert result.status == FutureResolutionStatus.COMPLETE
        artifact = await plane.get_sampler_artifact(result.result["path"])
        assert artifact.created_at == 123.0

    asyncio.run(run())


def test_exports_sharing_a_publish_version_both_finalize() -> None:
    async def run() -> None:
        plane, _, model_id = await plane_with_model()
        first = await plane.submit_sampler_export(
            export_request(model_id, seq_id=1, path=None, sampling_session_seq_id=0)
        )
        resolution = await plane.retrieve(first, timeout=1.0)
        assert resolution.status == FutureResolutionStatus.COMPLETE
        second = await plane.submit_sampler_export(
            export_request(model_id, seq_id=2, path="eval")
        )
        resolution = await plane.retrieve(second, timeout=1.0)
        assert resolution.status == FutureResolutionStatus.COMPLETE
        artifact = await plane.get_sampler_artifact(resolution.result["path"])
        assert artifact.publish_version == 7
        latest = await plane.get_sampler_artifact(
            f"tinker://{model_id}:train:0/sampler_weights/latest/000007"
        )
        assert latest.export_seq_id == 1

    asyncio.run(run())


def test_named_checkpoint_loads_on_a_fresh_control_plane(tmp_path: Path) -> None:
    async def run() -> None:
        storage = ModalSamplerStorage(Mock(), str(tmp_path))
        original, _, model_id = await plane_with_model()
        original.read_sampler_artifact = storage.read
        original.write_sampler_artifact = storage.write
        result = await original.retrieve(
            await original.submit_sampler_export(export_request(model_id)), timeout=1.0
        )
        path = result.result["path"]
        assert await original.kv.get(sampler_artifact_key(path)) is None
        latest_path = original._sampler_model_path(model_id, "latest")
        assert (await original.get_sampler_artifact(latest_path)).publish_version == 7

        engines = LocalEnginePlatform(DEFINITION, VersionedExecutor)
        ensure_pool = AsyncMock()
        fresh = ControlPlane(
            InMemoryKeyValueStore(),
            engines,
            clock=lambda: 101.0,
            read_sampler_artifact=storage.read,
            ensure_sampling_pool=ensure_pool,
        )
        session = await fresh.create_session()
        sampling = await fresh.create_sampling_session(
            session_id=session.session_id,
            sampling_session_seq_id=0,
            model_path=path,
            definition_ids={DEFINITION},
        )
        assert sampling.model_id == model_id
        assert sampling.publish_version == 7
        assert sampling.base_model == BASE_MODEL
        assert sampling.engine_definition_id == DEFINITION
        assert not sampling.latest
        ensure_pool.assert_awaited_once_with(sampling)
        assert await engines.list_instances() == ()
        assert await fresh.kv.get(sampler_artifact_key(path)) is None

        for seq, kwargs, message in (
            (1, {"base_model": "wrong-model"}, "base_model does not match"),
            (2, {"definition_ids": {"other"}}, "not deployed"),
        ):
            with pytest.raises(ValueError, match=message):
                await fresh.create_sampling_session(
                    session_id=session.session_id,
                    sampling_session_seq_id=seq,
                    model_path=path,
                    **kwargs,
                )
        assert ensure_pool.await_count == 1

    asyncio.run(run())


def test_durable_checkpoint_expiry_and_missing_paths(tmp_path: Path) -> None:
    async def run() -> None:
        storage = ModalSamplerStorage(Mock(), str(tmp_path))
        original, _, model_id = await plane_with_model()
        original.read_sampler_artifact = storage.read
        original.write_sampler_artifact = storage.write
        result = await original.retrieve(
            await original.submit_sampler_export(
                export_request(model_id, ttl_seconds=10)
            ),
            timeout=1.0,
        )
        fresh = ControlPlane(
            InMemoryKeyValueStore(),
            LocalEnginePlatform(DEFINITION, VersionedExecutor),
            clock=lambda: 110.0,
            read_sampler_artifact=storage.read,
        )
        path = result.result["path"]
        with pytest.raises(RecordUnavailable, match="expired"):
            await fresh.get_sampler_artifact(path)
        with pytest.raises(RecordNotFound):
            await fresh.get_sampler_artifact(path + "-missing")

    asyncio.run(run())


def test_export_retry_finishes_persistence_before_returning(tmp_path: Path) -> None:
    async def run() -> None:
        volume = Mock()
        volume.commit.side_effect = [OSError("commit failed"), None]
        storage = ModalSamplerStorage(volume, str(tmp_path))
        plane, _, model_id = await plane_with_model()
        plane.read_sampler_artifact = storage.read
        plane.write_sampler_artifact = storage.write
        request_id = await plane.submit_sampler_export(export_request(model_id))
        with pytest.raises(OSError, match="commit failed"):
            await plane.retrieve(request_id, timeout=1.0)
        result = await plane.retrieve(request_id, timeout=1.0)
        assert result.status == FutureResolutionStatus.COMPLETE
        assert (await storage.read(result.result["path"])).publish_version == 7
        assert volume.commit.call_count == 2

    asyncio.run(run())


@pytest.mark.parametrize("legacy", [False, True])
def test_named_export_retry_uses_metadata_after_trainer_and_receipt_are_lost(
    tmp_path: Path, legacy: bool
) -> None:
    async def run() -> None:
        storage = ModalSamplerStorage(Mock(), str(tmp_path))
        plane, _, model_id = await plane_with_model()
        if not legacy:
            plane.read_sampler_artifact = storage.read
            plane.write_sampler_artifact = storage.write
        request = export_request(model_id)
        request_id = await plane.submit_sampler_export(request)
        result = await plane.retrieve(request_id, timeout=1.0)
        path = result.result["path"]
        saved = await plane.get_sampler_artifact(path)
        original_entry = await plane.kv.get(sampler_artifact_key(path))
        assert (original_entry is not None) == legacy

        plane.read_sampler_artifact = storage.read
        plane.write_sampler_artifact = storage.write
        await plane.kv.delete(sampler_export_result_key(model_id, 1))
        for instance in await plane.engines.list_instances():
            await plane.engines.stop_instance(instance.instance_id)

        assert await plane.submit_sampler_export(request) == request_id
        assert (await plane.retrieve(request_id)).result == result.result
        assert await storage.read(path) == saved
        assert await plane.kv.get(sampler_artifact_key(path)) == original_entry
        assert await plane.engines.active_instances(DEFINITION) == ()

    asyncio.run(run())
