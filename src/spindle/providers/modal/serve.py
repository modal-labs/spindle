from __future__ import annotations

import asyncio
import ctypes
import ctypes.util
import ipaddress
import logging
import os
import secrets
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

try:
    # POSIX-only; unavailable on Windows.
    import fcntl
except ImportError:
    fcntl = None

import httpx
import modal
import modal.experimental
import uvicorn

from spindle.engine import Engine
from spindle.engine.backend_http import HttpBackendClient
from spindle.engine.http import create_engine_app
from spindle.stability import ALL_CAPTURES, CaptureStore
from spindle.usage import ContainerUsage
from spindle.startup_timing import TRAINER_COMPONENT, timeline
from spindle.telemetry.trainer import TrainerTelemetry

from .engines import EngineInstanceRecord, instance_key
from .kv import ModalKeyValueStore
from .trainer_reconciler import request_reconcile

ENGINE_PORT = 8000
TORCHRUN_MASTER_PORT = 29784
BACKEND_SHUTDOWN_TIMEOUT = 120.0
BACKEND_STARTUP_TIMEOUT = 60 * 60
BACKEND_OPERATION_TIMEOUT = 3 * 60 * 60
NCCL_HEARTBEAT_TIMEOUT = 30 * 60
_SIOCGIFADDR = 0x8915
_PROC_IF_INET6 = Path("/proc/net/if_inet6")


@dataclass(frozen=True)
class TorchrunCluster:
    """This host's place in a trainer that torchrun spans across hosts."""

    nodes: int
    node_rank: int
    master_addr: str
    host_addresses: tuple[str, ...]
    fabric_peers: tuple[int, ...] | None = None

    @property
    def is_head(self) -> bool:
        return self.node_rank == 0


def _normalize_ip(address: str) -> str:
    stripped = address.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped[1:-1]
    return stripped


def discover_torchrun_cluster(nodes: int, *, nvlink_fabric: bool) -> TorchrunCluster:
    if nodes < 1:
        raise ValueError("nodes must be positive")
    info = modal.experimental.get_cluster_info()
    ips = [_normalize_ip(ip) for ip in info.container_ips if ip and ip.strip()]
    if len(ips) != nodes:
        raise RuntimeError(
            f"Modal cluster size mismatch: expected {nodes} hosts, got {len(ips)}"
        )
    node_rank = int(info.rank)
    if not 0 <= node_rank < nodes:
        raise RuntimeError(f"Invalid Modal cluster rank {node_rank} for {nodes} hosts")
    fabric_peers = None
    if nvlink_fabric:
        fabric_peers = tuple(
            int(peer) for peer in modal.experimental.get_fabric_peers()
        )
        if fabric_peers != tuple(range(nodes)):
            raise RuntimeError(
                f"trainer host {node_rank} shares an NVLink fabric with hosts "
                f"{list(fabric_peers)}, not with all {nodes} trainer hosts"
            )
    ipv4_ips = getattr(info, "container_ipv4_ips", ()) or ()
    host_addresses = [ips[node_rank]]
    if node_rank < len(ipv4_ips) and ipv4_ips[node_rank]:
        normalized_v4 = _normalize_ip(ipv4_ips[node_rank])
        if normalized_v4 and normalized_v4 not in host_addresses:
            host_addresses.append(normalized_v4)
    return TorchrunCluster(
        nodes=nodes,
        node_rank=node_rank,
        master_addr=ips[0],
        host_addresses=tuple(host_addresses),
        fabric_peers=fabric_peers,
    )


class _SockAddr(ctypes.Structure):
    _fields_ = [("sa_family", ctypes.c_ushort), ("sa_data", ctypes.c_char * 14)]


class _SockAddrIn(ctypes.Structure):
    _fields_ = [
        ("sin_family", ctypes.c_ushort),
        ("sin_port", ctypes.c_ushort),
        ("sin_addr", ctypes.c_ubyte * 4),
        ("sin_zero", ctypes.c_char * 8),
    ]


class _SockAddrIn6(ctypes.Structure):
    _fields_ = [
        ("sin6_family", ctypes.c_ushort),
        ("sin6_port", ctypes.c_ushort),
        ("sin6_flowinfo", ctypes.c_uint32),
        ("sin6_addr", ctypes.c_ubyte * 16),
        ("sin6_scope_id", ctypes.c_uint32),
    ]


class _IfAddrs(ctypes.Structure):
    pass


_IfAddrs._fields_ = [
    ("ifa_next", ctypes.POINTER(_IfAddrs)),
    ("ifa_name", ctypes.c_char_p),
    ("ifa_flags", ctypes.c_uint),
    ("ifa_addr", ctypes.POINTER(_SockAddr)),
    ("ifa_netmask", ctypes.POINTER(_SockAddr)),
    ("ifa_ifu", ctypes.c_void_p),
    ("ifa_data", ctypes.c_void_p),
]


def _getifaddrs_addresses() -> (
    tuple[dict[str, ipaddress.IPv4Address], dict[str, list[ipaddress.IPv6Address]]]
    | None
):
    """Query libc getifaddrs() so IPv6 address order matches PyTorch Gloo exactly."""
    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        return None
    try:
        libc = ctypes.CDLL(libc_name, use_errno=True)
        getifaddrs = libc.getifaddrs
        getifaddrs.argtypes = [ctypes.POINTER(ctypes.POINTER(_IfAddrs))]
        getifaddrs.restype = ctypes.c_int
        freeifaddrs = libc.freeifaddrs
        freeifaddrs.argtypes = [ctypes.POINTER(_IfAddrs)]
        freeifaddrs.restype = None
    except (OSError, AttributeError):
        return None

    head = ctypes.POINTER(_IfAddrs)()
    if getifaddrs(ctypes.byref(head)) != 0:
        return None
    v4: dict[str, ipaddress.IPv4Address] = {}
    v6: dict[str, list[ipaddress.IPv6Address]] = {}
    try:
        current = head
        while current:
            entry = current.contents
            if entry.ifa_name and entry.ifa_addr:
                name = entry.ifa_name.decode("utf-8", errors="surrogateescape")
                family = entry.ifa_addr.contents.sa_family
                if family == socket.AF_INET and name not in v4:
                    sin = ctypes.cast(entry.ifa_addr, ctypes.POINTER(_SockAddrIn))
                    v4[name] = ipaddress.IPv4Address(bytes(sin.contents.sin_addr))
                elif family == socket.AF_INET6:
                    sin6 = ctypes.cast(entry.ifa_addr, ctypes.POINTER(_SockAddrIn6))
                    v6.setdefault(name, []).append(
                        ipaddress.IPv6Address(bytes(sin6.contents.sin6_addr))
                    )
            current = entry.ifa_next
    finally:
        freeifaddrs(head)
    return v4, v6


def _interface_ipv4_addrs() -> dict[str, ipaddress.IPv4Address]:
    if fcntl is None:
        return {}
    result: dict[str, ipaddress.IPv4Address] = {}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            for _, name in socket.if_nameindex():
                try:
                    packed = fcntl.ioctl(
                        sock.fileno(),
                        _SIOCGIFADDR,
                        struct.pack("256s", name.encode("utf-8")[:15]),
                    )
                except OSError:
                    continue
                result[name] = ipaddress.IPv4Address(packed[20:24])
    except OSError:
        return {}
    return result


def _interface_ipv6_addrs(
    ipv6_proc_path: Path = _PROC_IF_INET6,
) -> dict[str, list[ipaddress.IPv6Address]]:
    result: dict[str, list[ipaddress.IPv6Address]] = {}
    try:
        lines = ipv6_proc_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            addr = ipaddress.IPv6Address(bytes.fromhex(parts[0]))
        except ValueError:
            continue
        result.setdefault(parts[5], []).append(addr)
    return result


def gloo_interface(
    host_addresses: tuple[str, ...],
    *,
    ipv4_addrs: Mapping[str, ipaddress.IPv4Address] | None = None,
    ipv6_addrs: Mapping[str, list[ipaddress.IPv6Address]] | None = None,
) -> str:
    """Pick the interface whose first Gloo-bindable address matches a cluster address."""
    reachable = {
        ipaddress.ip_address(_normalize_ip(address).partition("%")[0])
        for address in host_addresses
    }
    if ipv4_addrs is None and ipv6_addrs is None:
        queried = _getifaddrs_addresses()
        if queried is not None:
            v4: Mapping[str, ipaddress.IPv4Address] = queried[0]
            v6: Mapping[str, list[ipaddress.IPv6Address]] = queried[1]
        else:
            v4 = _interface_ipv4_addrs()
            v6 = _interface_ipv6_addrs()
    else:
        v4 = _interface_ipv4_addrs() if ipv4_addrs is None else ipv4_addrs
        v6 = _interface_ipv6_addrs() if ipv6_addrs is None else ipv6_addrs
    names = list(dict.fromkeys([*v4.keys(), *v6.keys()]))
    for name in names:
        # Gloo selects AF_INET first on dual-stack interfaces, else the first AF_INET6 address.
        if name in v4:
            first: ipaddress.IPv4Address | ipaddress.IPv6Address = v4[name]
        else:
            addrs = v6.get(name, [])
            if not addrs:
                continue
            first = next((addr for addr in addrs if not addr.is_link_local), addrs[0])
        if first in reachable:
            return name
    raise RuntimeError(
        f"no network interface lists a cluster address ({', '.join(host_addresses)}) "
        "first; set GLOO_SOCKET_IFNAME in trainer_env to the interface trainer "
        "hosts reach each other on"
    )


def _spawn_backend(
    executor_reference: str,
    backend_socket: str,
    *,
    backend_env: dict[str, str] | None,
    nproc: int,
    cluster: TorchrunCluster | None,
) -> subprocess.Popen[bytes]:
    env = {**os.environ, **(backend_env or {})}
    env["PYTHONPATH"] = os.pathsep.join(
        [entry for entry in (env.get("PYTHONPATH"), *sys.path) if entry]
    )
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    env.setdefault("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
    env.setdefault("TORCH_NCCL_ENABLE_MONITORING", "1")
    env.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", str(NCCL_HEARTBEAT_TIMEOUT))
    env.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "2000")
    rendezvous: list[str] = []
    if cluster is not None:
        no_proxy: list[str] = []
        for raw in (env.get("no_proxy", ""), env.get("NO_PROXY", "")):
            for entry in raw.split(","):
                cleaned = entry.strip()
                if cleaned and cleaned not in no_proxy:
                    no_proxy.append(cleaned)
        for entry in ("127.0.0.1", "::1", cluster.master_addr, *cluster.host_addresses):
            if entry not in no_proxy:
                no_proxy.append(entry)
        env["no_proxy"] = ",".join(no_proxy)
        env["NO_PROXY"] = env["no_proxy"]
        if not env.get("GLOO_SOCKET_IFNAME"):
            env["GLOO_SOCKET_IFNAME"] = gloo_interface(cluster.host_addresses)
        if cluster.fabric_peers is not None:
            env["LOOM_FABRIC_PEERS"] = ",".join(map(str, cluster.fabric_peers))
        else:
            env.pop("LOOM_FABRIC_PEERS", None)
        rendezvous = [
            f"--nnodes={cluster.nodes}",
            f"--node-rank={cluster.node_rank}",
            f"--master-addr={cluster.master_addr}",
            f"--master-port={TORCHRUN_MASTER_PORT}",
        ]
    launcher = (
        [sys.executable, "-m"]
        if nproc == 1 and cluster is None
        else [
            sys.executable,
            "-m",
            "torch.distributed.run",
            *rendezvous,
            f"--nproc-per-node={nproc}",
            "-m",
        ]
    )
    return subprocess.Popen(
        [*launcher, "spindle.engine.backend_http", executor_reference, backend_socket],
        env=env,
        start_new_session=True,
    )


def _signal_backend(backend: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    try:
        os.killpg(backend.pid, sig)
    except ProcessLookupError:
        pass


def _stop_backend(backend: subprocess.Popen[bytes]) -> None:
    running = backend.poll() is None
    _signal_backend(backend, signal.SIGTERM if running else signal.SIGKILL)
    if running:
        try:
            backend.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _signal_backend(backend, signal.SIGKILL)
            backend.wait(timeout=10)


def run_backend_follower_host(
    executor_reference: str,
    *,
    cluster: TorchrunCluster,
    backend_env: dict[str, str] | None = None,
    nproc: int = 1,
) -> None:
    """Run a follower host's ranks until the head host closes them."""
    if cluster.is_head:
        raise ValueError("host 0 serves the engine; it is not a follower")
    backend = _spawn_backend(
        executor_reference,
        os.devnull,
        backend_env=backend_env,
        nproc=nproc,
        cluster=cluster,
    )
    terminated = False
    previous_sigterm = None

    def _on_sigterm(_signum: int, _frame: object) -> None:
        nonlocal terminated
        terminated = True
        _signal_backend(backend, signal.SIGTERM)

    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        returncode = backend.wait()
    finally:
        try:
            _stop_backend(backend)
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
    if terminated:
        raise SystemExit(128 + signal.SIGTERM)
    if returncode:
        raise RuntimeError(f"backend exited with code {returncode}")


async def _kick_trainer_reconciler(definition_id: str) -> None:
    async def spawn(delay_seconds: float) -> str:
        function = modal.Function.from_name(
            os.environ.get("SPINDLE_APP_NAME", "spindle"),
            "trainer_reconciler",
        )
        call = await function.spawn.aio(delay_seconds)
        return call.object_id

    await request_reconcile(spawn, definition_id)


async def serve_engine(
    kv: ModalKeyValueStore,
    make_server: Callable[[], Awaitable[Engine]],
    *,
    definition_id: str,
    revision: str,
    instance_id: str,
    notify_reconciler: bool = True,
    backend_startup: Callable[[], dict | None] | None = None,
) -> None:
    startup = timeline(TRAINER_COMPONENT, instance_id=instance_id)
    spawned = await kv.get(instance_key(instance_id))
    spawned_at = spawned.get("spawned_at") if isinstance(spawned, dict) else None
    record = EngineInstanceRecord(
        instance_id=instance_id,
        definition_id=definition_id,
        revision=revision,
        state="starting",
        call_id=modal.current_function_call_id(),
        boot_id=uuid.uuid4().hex,
        spawned_at=spawned_at,
        started_at=startup.origin,
    )
    await kv.put(instance_key(instance_id), record.model_dump(mode="json"))
    startup.mark(
        "engine_record_starting",
        queue_s=None if spawned_at is None else round(startup.origin - spawned_at, 3),
    )
    engine = None
    trainer_telemetry = None
    try:
        engine = await make_server()
        startup.mark("backend_ready")

        trainer_telemetry = TrainerTelemetry(
            instance_id,
            definition_id,
            record.boot_id,
            scoped=bool(os.environ.get("SPINDLE_SCOPED_REGISTRY")),
        )
        engine.observer = trainer_telemetry
        token = secrets.token_urlsafe(16)
        engine_app = create_engine_app(engine, token=token)
        with modal.forward(ENGINE_PORT) as tunnel:
            ready_at = time.time()
            startup.mark(
                "engine_serving",
                since_spawn_s=None
                if spawned_at is None
                else round(ready_at - spawned_at, 3),
            )
            record = record.model_copy(
                update={
                    "state": "running",
                    "url": tunnel.url,
                    "token": token,
                    "ready_at": ready_at,
                    "startup": {
                        "trainer": startup.as_dict(),
                        "backend": None
                        if backend_startup is None
                        else backend_startup(),
                    },
                }
            )
            await kv.put(instance_key(instance_id), record.model_dump(mode="json"))
            try:
                if notify_reconciler:
                    await _kick_trainer_reconciler(definition_id)
            except Exception:
                logging.getLogger(__name__).exception(
                    "trainer reconcile %s",
                    definition_id,
                )
            server = uvicorn.Server(
                uvicorn.Config(engine_app, host="0.0.0.0", port=ENGINE_PORT)
            )
            await server.serve()
    finally:
        try:
            if engine is not None:
                await engine.close()
                if trainer_telemetry is not None:
                    trainer_telemetry.close()
        finally:
            record = record.model_copy(update={"state": "stopped"})
            await kv.put(instance_key(instance_id), record.model_dump(mode="json"))


def run_engine_with_backend(
    kv: ModalKeyValueStore,
    executor_reference: str,
    *,
    definition_id: str,
    revision: str,
    instance_id: str,
    backend_env: dict[str, str] | None = None,
    nproc: int = 1,
    max_models: int = 8,
    checkpoint_persistence_concurrency: int = 1,
    sampler_persistence_concurrency: int = 1,
    max_forward_backward_batch: int | None = None,
    max_forward_backward_models: int | None = None,
    startup_timeout: float = BACKEND_STARTUP_TIMEOUT,
    operation_timeout: float = BACKEND_OPERATION_TIMEOUT,
    notify_reconciler: bool = True,
    on_startup_error: Callable[[Exception], Awaitable[None]] | None = None,
    on_ready: Callable[[], None] | None = None,
    usage: Callable[[], ContainerUsage] | None = None,
    capture_store: CaptureStore | None = None,
    supported_captures: frozenset[str] = ALL_CAPTURES,
    auto_apply_mask: bool = True,
    cluster: TorchrunCluster | None = None,
) -> None:
    if cluster is not None and not cluster.is_head:
        raise ValueError("only host 0 of a multi-host backend serves the engine")
    world_size = nproc * (cluster.nodes if cluster is not None else 1)
    if checkpoint_persistence_concurrency > 1 and world_size != 1:
        raise ValueError(
            "parallel checkpoint persistence requires a single-process executor"
        )
    if sampler_persistence_concurrency > 1 and world_size != 1:
        raise ValueError(
            "parallel sampler persistence requires a single-process executor"
        )
    backend_socket = f"/tmp/spindle-backend-{uuid.uuid4().hex}.sock"
    try:
        backend = _spawn_backend(
            executor_reference,
            backend_socket,
            backend_env=backend_env,
            nproc=nproc,
            cluster=cluster,
        )
    except Exception as exc:
        if on_startup_error is not None:

            async def _report_startup_error(error: Exception) -> None:
                await on_startup_error(error)

            asyncio.run(_report_startup_error(exc))
        raise
    timeline(TRAINER_COMPONENT, instance_id=instance_id).mark("backend_spawned")
    backend_startup: dict | None = None

    executor = HttpBackendClient(
        "http://backend",
        transport=httpx.AsyncHTTPTransport(
            uds=backend_socket,
            limits=httpx.Limits(max_keepalive_connections=0),
        ),
        read_timeout=operation_timeout,
        # A lost command response leaves gradient/optimizer state uncertain.
        # Terminate all ranks so the process monitor exits the engine instead
        # of leaving its model (and GPUs) live after the client has failed.
        on_transport_error=lambda: _signal_backend(backend, signal.SIGKILL),
    )

    ready = False

    async def make_server() -> Engine:
        nonlocal ready, backend_startup
        try:
            async with asyncio.timeout(startup_timeout):
                while True:
                    if backend.poll() is not None:
                        raise RuntimeError(
                            f"backend exited with code {backend.returncode}"
                        )
                    try:
                        health = await executor.http.get("/healthz")
                        if health.is_success:
                            ready = True
                            if on_ready is not None:
                                on_ready()
                            try:
                                backend_startup = health.json().get("startup")
                            except ValueError:
                                backend_startup = None
                            return Engine(
                                executor,
                                max_models=max_models,
                                checkpoint_persistence_concurrency=checkpoint_persistence_concurrency,
                                sampler_persistence_concurrency=sampler_persistence_concurrency,
                                max_forward_backward_batch=max_forward_backward_batch,
                                max_forward_backward_models=max_forward_backward_models,
                                usage=usage() if usage is not None else None,
                                capture_store=capture_store,
                                supported_captures=supported_captures,
                                auto_apply_mask=auto_apply_mask,
                            )
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(2)
        except TimeoutError as exc:
            _signal_backend(backend, signal.SIGTERM)
            raise TimeoutError(
                f"backend startup exceeded {startup_timeout:g}s"
            ) from exc

    async def serve_until_backend_exits() -> None:
        serving = asyncio.create_task(
            serve_engine(
                kv,
                make_server,
                definition_id=definition_id,
                revision=revision,
                instance_id=instance_id,
                notify_reconciler=notify_reconciler,
                backend_startup=lambda: backend_startup,
            )
        )
        try:
            while backend.poll() is None and not serving.done():
                await asyncio.sleep(2)
            if serving.done():
                await serving
                return
            raise RuntimeError(f"backend exited with code {backend.returncode}")
        except Exception as exc:
            if not ready and on_startup_error is not None:
                await on_startup_error(exc)
            raise
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
            if backend.poll() is None:
                try:
                    await asyncio.wait_for(
                        executor.shutdown_backend(),
                        timeout=BACKEND_SHUTDOWN_TIMEOUT,
                    )
                except Exception:
                    logging.getLogger(__name__).exception("close backend")
            await executor.close()

    try:
        asyncio.run(serve_until_backend_exits())
    finally:
        try:
            _stop_backend(backend)
        finally:
            Path(backend_socket).unlink(missing_ok=True)
