import asyncio
import ctypes
import ipaddress
import json
import signal
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from spindle.engine import FutureStatus
from spindle.engine.backend_http import HttpBackendClient
from spindle.providers.modal import serve


@pytest.mark.slow
def test_backend_socket_serves_commands_and_is_removed_on_exit(monkeypatch):
    paths = []
    popen = serve.subprocess.Popen

    def start(args, **kwargs):
        paths.append(Path(args[-1]))
        return popen(args, **kwargs)

    async def serving(kv, make_server, **kwargs):
        engine = await make_server()
        try:
            assert paths[0].is_socket()
            await engine.accept_model(
                "model-a", {"base_model": "test/model", "parameterization": "full"}
            )
            assert await engine.model_ids() == ("model-a",)
        finally:
            await engine.close()

    monkeypatch.setattr(serve.subprocess, "Popen", start)
    monkeypatch.setattr(serve, "serve_engine", serving)
    serve.run_engine_with_backend(
        None,
        "tests.support:EchoExecutor",
        definition_id="test",
        revision="test",
        instance_id="test",
        startup_timeout=10,
    )
    assert len(paths) == 1
    assert not paths[0].exists()


@pytest.mark.slow
@pytest.mark.parametrize("error_type", [httpx.ReadError, httpx.ReadTimeout])
def test_backend_transport_failure_terminates_ranks_and_exits_engine(
    monkeypatch, error_type
):
    class Backend:
        pid = 12345
        returncode = None

        def poll(self):
            return self.returncode

    backend = Backend()
    signals = []
    posted = []
    observed = []
    closed = []

    def popen(args, **kwargs):
        assert kwargs["start_new_session"] is True
        return backend

    def killpg(pid, sig):
        assert pid == backend.pid
        signals.append(sig)
        backend.returncode = -sig

    async def transport(request):
        posted.append(request.url.path)
        if request.url.path == "/execute_forward_backward_batch":
            raise error_type("lost worker response", request=request)
        return httpx.Response(200, json={"result": None})

    def executor(url, **kwargs):
        kwargs["transport"] = httpx.MockTransport(transport)
        return HttpBackendClient(url, **kwargs)

    async def serving(kv, make_server, **kwargs):
        engine = await make_server()
        try:
            await engine.accept_model("model-a", {"base_model": "test/model"})
            request_id = await engine.forward_backward(
                json.dumps(
                    {
                        "model_id": "model-a",
                        "seq_id": 1,
                        "forward_backward_input": {
                            "data": [],
                            "loss_fn": "cross_entropy",
                        },
                    }
                ).encode(),
                "application/json",
            )
            observed.append(await engine.retrieve_future(request_id, timeout=1))
            # Model remains registered. It must not require the idle sweeper to
            # notice a dead controller before the process monitor exits.
            assert await engine.model_ids() == ("model-a",)
            await asyncio.Event().wait()
        finally:
            await engine.close()
            closed.append(True)

    monkeypatch.setattr(serve.subprocess, "Popen", popen)
    monkeypatch.setattr(serve.os, "killpg", killpg)
    monkeypatch.setattr(serve, "HttpBackendClient", executor)
    monkeypatch.setattr(serve, "serve_engine", serving)

    with pytest.raises(RuntimeError, match="backend exited with code"):
        serve.run_engine_with_backend(
            None,
            "unused:executor",
            definition_id="test",
            revision="test",
            instance_id="test",
        )
    assert observed[0].status == FutureStatus.FAILED
    assert signals and all(sig == signal.SIGKILL for sig in signals)
    assert posted.count("/execute_forward_backward_batch") == 1
    assert closed == [True]


def test_backend_startup_failure_is_reported_before_health_ready(monkeypatch):
    class Backend:
        pid = 12345
        returncode = 1

        def poll(self):
            return self.returncode

    backend = Backend()
    errors = []
    monkeypatch.setattr(serve.subprocess, "Popen", lambda *args, **kwargs: backend)
    monkeypatch.setattr(serve.os, "killpg", lambda *args: None)

    async def record(error):
        errors.append(str(error))

    with pytest.raises(RuntimeError, match="backend exited with code 1"):
        serve.run_engine_with_backend(
            None,
            "unused:executor",
            definition_id="test",
            revision="test",
            instance_id="test",
            on_startup_error=record,
        )
    assert errors == ["backend exited with code 1"]


def test_discover_torchrun_cluster_validates_fabric_and_normalizes_ipv6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = SimpleNamespace(
        rank=1,
        container_ips=["[2001:db8::1]", "2001:db8::2", "2001:db8::3", "2001:db8::4"],
        container_ipv4_ips=[],
    )
    monkeypatch.setattr(serve.modal.experimental, "get_cluster_info", lambda: info)
    monkeypatch.setattr(
        serve.modal.experimental, "get_fabric_peers", lambda: [0, 1, 2, 3]
    )

    cluster = serve.discover_torchrun_cluster(4, nvlink_fabric=True)
    assert cluster == serve.TorchrunCluster(
        nodes=4,
        node_rank=1,
        master_addr="2001:db8::1",
        host_addresses=("2001:db8::2",),
        fabric_peers=(0, 1, 2, 3),
    )

    monkeypatch.setattr(serve.modal.experimental, "get_fabric_peers", lambda: [0, 1])
    with pytest.raises(RuntimeError, match="NVLink fabric"):
        serve.discover_torchrun_cluster(4, nvlink_fabric=True)

    bad_rank = SimpleNamespace(
        rank=4,
        container_ips=["2001:db8::1", "2001:db8::2"],
        container_ipv4_ips=[],
    )
    monkeypatch.setattr(serve.modal.experimental, "get_cluster_info", lambda: bad_rank)
    with pytest.raises(RuntimeError, match="Invalid Modal cluster rank"):
        serve.discover_torchrun_cluster(2, nvlink_fabric=False)


class FakeLibc:
    """A libc whose getifaddrs() lists the given (interface, address) pairs in order."""

    def __init__(self, addresses: list[tuple[str, str]]) -> None:
        self.entries = []
        for name, text in addresses:
            address = ipaddress.ip_address(text)
            if isinstance(address, ipaddress.IPv4Address):
                sockaddr = serve._SockAddrIn(
                    sin_family=socket.AF_INET,
                    sin_addr=(ctypes.c_ubyte * 4)(*address.packed),
                )
            else:
                sockaddr = serve._SockAddrIn6(
                    sin6_family=socket.AF_INET6,
                    sin6_addr=(ctypes.c_ubyte * 16)(*address.packed),
                )
            entry = serve._IfAddrs(
                ifa_name=name.encode(),
                ifa_addr=ctypes.cast(
                    ctypes.pointer(sockaddr), ctypes.POINTER(serve._SockAddr)
                ),
            )
            if self.entries:
                self.entries[-1].ifa_next = ctypes.pointer(entry)
            self.entries.append(entry)

        def getifaddrs(head) -> int:
            head._obj.contents = self.entries[0]
            return 0

        self.getifaddrs = getifaddrs
        self.freeifaddrs = lambda head: None


@pytest.mark.parametrize(
    ("addresses", "expected"),
    [
        ([("fabric0", "2001:db8::2"), ("fabric0", "fe80::1")], "fabric0"),
        ([("fabric0", "fe80::1"), ("fabric0", "2001:db8::2")], None),
        ([("lo", "::1"), ("lo", "2001:db8::2")], None),
        ([("eth0", "192.0.2.10"), ("eth0", "2001:db8::2")], None),
        (
            [
                ("eth0", "fe80::1"),
                ("fabric0", "2001:db8::2"),
                ("eth0", "2001:db8::2"),
            ],
            "fabric0",
        ),
    ],
    ids=[
        "routable-first",
        "link-local-first",
        "loopback-first",
        "unreachable-first",
        "skips-to-next-interface",
    ],
)
def test_gloo_interface_judges_each_interface_by_its_first_address(
    monkeypatch: pytest.MonkeyPatch,
    addresses: list[tuple[str, str]],
    expected: str | None,
) -> None:
    libc = FakeLibc(addresses)
    monkeypatch.setattr(serve.ctypes, "CDLL", lambda *args, **kwargs: libc)
    # Matching a host address does not make link-local or loopback usable.
    host_addresses = ("2001:db8::2", "fe80::1", "::1")
    if expected is not None:
        assert serve.gloo_interface(host_addresses) == expected
    else:
        with pytest.raises(RuntimeError, match="GLOO_SOCKET_IFNAME"):
            serve.gloo_interface(host_addresses)


@pytest.mark.skipif(sys.platform != "linux", reason="uses the Linux sockaddr layout")
def test_first_interface_addresses_reads_libc() -> None:
    loopback = serve._first_interface_addresses()["lo"]
    assert loopback == ipaddress.IPv4Address("127.0.0.1")


def test_follower_and_head_role_guards_and_torchrun_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = serve.TorchrunCluster(
        nodes=4,
        node_rank=0,
        master_addr="2001:db8::1",
        host_addresses=("2001:db8::1",),
        fabric_peers=(0, 1, 2, 3),
    )
    follower = serve.TorchrunCluster(
        nodes=4,
        node_rank=2,
        master_addr="2001:db8::1",
        host_addresses=("2001:db8::3",),
        fabric_peers=(0, 1, 2, 3),
    )

    with pytest.raises(ValueError, match="not a follower"):
        serve.run_backend_follower_host("unused:executor", cluster=head, nproc=4)
    with pytest.raises(ValueError, match="only host 0"):
        serve.run_engine_with_backend(
            None,
            "unused:executor",
            definition_id="test",
            revision="test",
            instance_id="test",
            cluster=follower,
        )

    spawned: list[tuple[list[str], dict[str, str]]] = []

    class FakeProc:
        pid = 99999

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def fake_popen(cmd: list[str], *, env: dict[str, str], **_: object) -> FakeProc:
        spawned.append((cmd, env))
        return FakeProc()

    monkeypatch.setattr(serve.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(serve.os, "killpg", lambda *_: None)
    monkeypatch.setattr(serve, "gloo_interface", lambda _: "fabric0")
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", ".modal.local")

    serve.run_backend_follower_host("mod:build", cluster=follower, nproc=4)
    cmd, env = spawned[0]
    assert "--nnodes=4" in cmd
    assert "--node-rank=2" in cmd
    assert "--master-addr=2001:db8::1" in cmd
    assert "--nproc-per-node=4" in cmd
    assert env["LOOM_FABRIC_PEERS"] == "0,1,2,3"
    assert env["GLOO_SOCKET_IFNAME"] == "fabric0"
    assert ".modal.local" in env["NO_PROXY"] and "2001:db8::1" in env["NO_PROXY"]
