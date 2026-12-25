"""``ModalFlashPool`` — the ``Pool`` instance for a Modal Flash service.

Replicas are the Flash containers; the gateway is the Flash URL. This is a *client*
to a running pool — reach, enumerate — not the pool's deployment.

The ``*_async`` overrides use the Modal SDK's native ``.aio()`` interface (every Modal
call is synchronicity-wrapped and awaitable), so async callers never park a worker
thread just to wait on Modal's own event loop.
"""

from __future__ import annotations

from typing import Any

import modal
from modal._utils.async_utils import synchronize_api
from modal.client import _Client
from modal.config import config
from modal_proto import api_pb2

from spindle.weight_sync.pool import Pool


class ModalFlashPool(Pool):
    def __init__(self, app_name: str, cls_name: str) -> None:
        self.app_name = app_name
        self.cls_name = cls_name

    def _server(self) -> modal.Server:
        return modal.Server.from_name(self.app_name, self.cls_name)

    def gateway_url(self) -> str:
        return self._require_gateway(self._server().get_url())

    async def gateway_url_async(self) -> str:
        return self._require_gateway(await self._server().get_url.aio())

    def _require_gateway(self, url: str | None) -> str:
        if not url:
            raise RuntimeError(
                f"no gateway URL for {self.app_name}.{self.cls_name} — deploy the app first"
            )
        return str(url).rstrip("/")

    def discover_replicas(self) -> list[str]:
        return _replica_urls(list_flash_containers(self.app_name, self.cls_name))

    async def discover_replicas_async(self) -> list[str]:
        return _replica_urls(
            await list_flash_containers_async(self.app_name, self.cls_name)
        )


@synchronize_api
async def _flash_containers(app_name: str, cls_name: str) -> list[Any]:
    client = await _Client.from_env()
    fn = await client.stub.FunctionGet(
        api_pb2.FunctionGetRequest(
            app_name=app_name,
            object_tag=cls_name,
            environment_name=config.get("environment") or "",
        )
    )
    response = await client.stub.FlashContainerList(
        api_pb2.FlashContainerListRequest(function_id=fn.function_id)
    )
    return list(response.containers)


def list_flash_containers(app_name: str, cls_name: str) -> list[Any]:
    """Return live containers for an ``@app.server`` function.

    Modal's experimental helper resolves ``<Class>.*``, while ``@app.server``
    registers the plain ``<Class>`` tag. Resolve that function first, then list
    its Flash containers by function id.
    """
    return _flash_containers(app_name, cls_name)


async def list_flash_containers_async(app_name: str, cls_name: str) -> list[Any]:
    return await _flash_containers.aio(app_name, cls_name)


def _replica_urls(containers: list[Any]) -> list[str]:
    return [_normalize_url(h) for c in containers if (h := _host(c))]


def _host(container: object) -> str | None:
    if isinstance(container, dict):
        return container.get("host")
    return getattr(container, "host", None)


def _normalize_url(host: str) -> str:
    host = str(host).rstrip("/")
    return host if host.startswith(("http://", "https://")) else f"https://{host}"
