from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

import modal

from spindle.control_plane.deployments import RegistryUnavailable
from spindle.errors import RequestRejected

from ..contracts import (
    SamplingTask,
    SamplingTaskState,
    SamplingTaskStatus,
    SessionKeyValueStores,
)

logger = logging.getLogger(__name__)

SpawnSamplingTask = Callable[[SamplingTask], Awaitable[str]]


def call_key(request_id: str) -> str:
    return f"sampling_call:{request_id}"


REJECTED = "sample_rejected"


def rejected_sample(error: RequestRejected) -> dict[str, str]:
    """The result of a request the sampler cannot serve; raising would make Modal retry it."""
    return {"type": REJECTED, "error": str(error)}


class ModalSamplingTaskPlatform:
    def __init__(
        self,
        stores: SessionKeyValueStores,
        spawn: SpawnSamplingTask,
    ) -> None:
        self.stores = stores
        self.spawn = spawn

    async def submit(self, task: SamplingTask) -> str:
        store = self.stores.for_session(task.session_id)
        key = call_key(task.request_id)
        existing = await store.get(key)
        if existing is not None:
            return str(existing)
        call_id = await self.spawn(task)
        inserted = await store.put_if_absent(key, call_id)
        if inserted.created:
            return call_id
        await modal.FunctionCall.from_id(call_id).cancel.aio()
        return str(inserted.value)

    async def retrieve(
        self,
        task_id: str,
        timeout: float = 0.0,
    ) -> SamplingTaskState | None:
        try:
            result = await modal.FunctionCall.from_id(task_id).get.aio(timeout=timeout)
        except TimeoutError:
            return SamplingTaskState(SamplingTaskStatus.PENDING)
        except (modal.exception.NotFoundError, modal.exception.OutputExpiredError):
            return None
        except RegistryUnavailable as exc:
            # The client resubmits a lost sample.
            logger.warning("sample %s lost: %s", task_id, exc)
            return None
        except (
            modal.exception.ConnectionError,
            modal.exception.InternalError,
            modal.exception.ResourceExhaustedError,
            modal.exception.ServiceError,
            OSError,
        ):
            return SamplingTaskState(SamplingTaskStatus.PENDING)
        except Exception as exc:  # noqa: BLE001
            return SamplingTaskState(SamplingTaskStatus.FAILED, error=str(exc))
        if isinstance(result, dict) and result.get("type") == REJECTED:
            return SamplingTaskState(
                SamplingTaskStatus.FAILED, error=result["error"], category="user"
            )
        return SamplingTaskState(SamplingTaskStatus.COMPLETE, result=result)
