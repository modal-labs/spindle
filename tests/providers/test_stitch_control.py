import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal import stitch_control
from spindle.providers.modal.lora_pool import LoraPoolSpec
from spindle.providers.modal.stitch_control import (
    StitchAdapterPublisher,
    pool_key,
    stale_snapshots,
    withdraw_stale,
)

POOL = LoraPoolSpec("qwen35-9b-lora-16k")


def identity(model_id: str, version: int) -> str:
    return f"{model_id}/weight_v{version:06d}"


class Control:
    """The publishing half of a Stitch control service."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.rejected: set[str] = set()
        control = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                request = json.loads(body)
                assert self.path == "/adapters"
                control.requests.append(request)
                self.send_response(422 if request["path"] in control.rejected else 200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.run = {
            "control_url": f"http://127.0.0.1:{self.server.server_port}",
            "start_id": "start-1",
        }

    def calls(self) -> list[tuple[str, bool]]:
        assert all(request["start_id"] == "start-1" for request in self.requests)
        return [(item["path"], item["withdrawn"]) for item in self.requests]


@pytest.fixture
def control() -> Iterator[Control]:
    control = Control()
    thread = threading.Thread(target=control.server.serve_forever)
    thread.start()
    yield control
    control.server.shutdown()
    thread.join()
    control.server.server_close()


def test_only_the_newest_versions_of_live_models_stay_staged() -> None:
    staged = [identity("live", version) for version in (1000002, 9, 10, 11)]
    staged += [identity("dead", 1), identity("new", 1)]
    assert stale_snapshots(staged, {"live", "new"}) == [
        identity("live", 9),
        identity("dead", 1),
    ]


def test_withdrawing_continues_after_a_failure(
    control: Control, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def staged(pool: LoraPoolSpec) -> list[str]:
        return [identity("dead", version) for version in (1, 2, 3)]

    monkeypatch.setattr(stitch_control, "staged_snapshots", staged)
    control.rejected = {identity("dead", 2)}
    asyncio.run(withdraw_stale(POOL, control.run, set()))
    assert sorted(control.calls()) == [
        (identity("dead", version), True) for version in (1, 2, 3)
    ]
    assert "could not withdraw dead/weight_v000002" in caplog.text


@pytest.fixture
def publisher(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[dict | None], StitchAdapterPublisher]:
    class Thread(threading.Thread):
        def start(self) -> None:
            super().start()
            self.join()

    monkeypatch.setattr(stitch_control, "threading", SimpleNamespace(Thread=Thread))

    def create(record: dict | None) -> StitchAdapterPublisher:
        store = InMemoryKeyValueStore()
        if record is not None:
            asyncio.run(store.put(pool_key(POOL), record))
        monkeypatch.setattr(stitch_control, "shared_kv", lambda: store)
        return StitchAdapterPublisher(POOL)

    return create


def test_trainer_stages_each_save_and_withdraws_old_ones(
    control: Control, publisher: Callable[[dict | None], StitchAdapterPublisher]
) -> None:
    publish = publisher({**POOL.as_dict(), **control.run})
    for version in (1, 2, 2, 3, 4):
        publish("model-a", version)
    publish("model-b", 1)
    assert control.calls() == [
        (identity("model-a", 1), False),
        (identity("model-a", 2), False),
        (identity("model-a", 2), False),
        (identity("model-a", 3), False),
        (identity("model-a", 4), False),
        (identity("model-a", 1), True),
        (identity("model-b", 1), False),
    ]


@pytest.mark.parametrize(
    "record",
    [None, LoraPoolSpec("qwen35-9b-lora-16k", stitch=False).as_dict()],
    ids=["not deployed", "older release"],
)
def test_trainer_skips_pools_without_a_stitch_run(
    publisher: Callable[[dict | None], StitchAdapterPublisher],
    caplog: pytest.LogCaptureFixture,
    record: dict | None,
) -> None:
    publisher(record)("model-a", 1)
    assert not caplog.records


def test_trainer_survives_a_rejected_adapter(
    control: Control,
    publisher: Callable[[dict | None], StitchAdapterPublisher],
    caplog: pytest.LogCaptureFixture,
) -> None:
    control.rejected = {identity("model-a", 1)}
    publish = publisher(control.run)
    publish("model-a", 1)
    publish("model-a", 2)
    assert "could not stage model-a/weight_v000001" in caplog.text
    assert control.calls()[-1] == (identity("model-a", 2), False)
