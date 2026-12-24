import inspect
import json
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import tinker
from stitch.types import VersionRef
from tinker import types

from spindle import tinker as spindle_tinker
from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.engine import OperationKind
from spindle.engine.operations import SaveWeightsForSamplerPayload
from spindle.inference.bulletin import PEFT_FILES, SnapshotBulletin
from spindle.inference.lora_sidecar import create_app
from spindle.inference.sampling import sample_task
from spindle.providers import SamplingTask
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
    LocalSamplingTaskPlatform,
)
from tests.support import TinkerStubExecutor, serve

pytestmark = pytest.mark.usefixtures("sdk_garbage_collected_off_loop")

BASE_MODEL = "Qwen/Qwen3-8B"
DEFINITION = "qwen3_8b"
SDK_SENDS_KIND = (
    "kind"
    in inspect.signature(
        tinker.TrainingClient.save_weights_and_get_sampling_client
    ).parameters
)


SamplingClient = tinker.SamplingClient | spindle_tinker.StabilitySamplingClient


class OneAdapterEngine:
    def __init__(self) -> None:
        self.paths: dict[str, Path] = {}
        self.loaded: OrderedDict[str, int] = OrderedDict()
        self.loads = 0

    def load(self, name: str) -> None:
        self.loaded[name] = int((self.paths[name] / PEFT_FILES[0]).read_bytes())
        self.loads += 1
        while len(self.loaded) > 1:
            self.loaded.popitem(last=False)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path == "/load_lora_adapter":
            self.paths[payload["lora_name"]] = Path(payload["lora_path"])
            self.load(payload["lora_name"])
            return httpx.Response(200, json={"success": True})
        name = payload["lora_path"]
        if name not in self.loaded:
            self.load(name)
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "output_token_logprobs": [[-0.5, self.loaded[name], None]],
                    "finish_reason": {"type": "length"},
                }
            },
        )


class Deployment:
    def __init__(self, root: Path, stack: ExitStack) -> None:
        bulletin = SnapshotBulletin(root)
        self.versions: list[int] = []
        self.engines = [OneAdapterEngine(), OneAdapterEngine()]
        self.replica = 0
        urls = [
            stack.enter_context(
                serve(
                    create_app(
                        bulletin,
                        "http://sglang",
                        transport=httpx.MockTransport(engine),
                    )
                )
            )
            for engine in self.engines
        ]
        versions = self.versions

        class PublishingExecutor(TinkerStubExecutor):
            async def persist_snapshot(
                self,
                model_id: str,
                kind: OperationKind,
                payload: object,
                capture: object,
            ) -> object:
                result = await super().persist_snapshot(
                    model_id, kind, payload, capture
                )
                if kind == OperationKind.SAVE_WEIGHTS_FOR_SAMPLER:
                    assert isinstance(payload, SaveWeightsForSamplerPayload)
                    version = payload.publish_version
                    versions.append(version)
                    bulletin.publish_bytes(
                        VersionRef(model_id, version),
                        dict.fromkeys(PEFT_FILES, str(version).encode()),
                    )
                return result

        async def sample(task: SamplingTask) -> object:
            return await sample_task(
                asdict(task), urls[self.replica], retry_timeout=5.0
            )

        plane = ControlPlane(
            InMemoryKeyValueStore(),
            LocalEnginePlatform(DEFINITION, PublishingExecutor),
            sampling_tasks=LocalSamplingTaskPlatform(sample),
        )
        definition = SimpleNamespace(
            definition_id=DEFINITION,
            name=DEFINITION,
            model=BASE_MODEL,
            parameterization="lora",
            max_context_length=32_768,
        )
        app = create_control_plane_app(
            plane, (definition,), api_key="tml-test", retrieve_window=5.0
        )
        self.service = tinker.ServiceClient(
            base_url=stack.enter_context(serve(app)), api_key="tml-test"
        )

    def version_served(self, client: SamplingClient, replica: int) -> int:
        self.replica = replica
        response = client.sample(
            prompt=types.ModelInput.from_ints([1]),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1),
        ).result(timeout=30)
        return response.sequences[0].tokens[0]


@pytest.fixture
def deployment(tmp_path: Path) -> Iterator[Deployment]:
    with ExitStack() as stack:
        yield Deployment(tmp_path, stack)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("kind", [None, "snapshot", "inflight"])
def test_clients_reach_the_requested_adapter_after_an_update(
    deployment: Deployment, kind: str | None, wrapped: bool
) -> None:
    if kind is not None and not SDK_SENDS_KIND:
        pytest.skip("this Tinker SDK has no sampling client kinds")
    options = {} if kind is None else {"kind": kind}
    training = deployment.service.create_lora_training_client(base_model=BASE_MODEL)

    def save_and_sample_client() -> SamplingClient:
        if wrapped:
            return spindle_tinker.save_weights_and_get_sampling_client(
                training, **options
            )
        client = training.save_weights_and_get_sampling_client(**options)
        return client.result(timeout=30) if hasattr(client, "result") else client

    before = save_and_sample_client()
    old = deployment.versions[-1]
    assert deployment.version_served(before, replica=0) == old

    training.optim_step(types.AdamParams(learning_rate=1e-4)).result(timeout=30)
    after = save_and_sample_client()
    new = deployment.versions[-1]
    assert new > old

    fixed = SDK_SENDS_KIND and kind != "inflight"
    expected = old if fixed else new
    warm, fresh = 0, 1
    for replica in (warm, fresh, warm, fresh):
        assert deployment.version_served(after, replica) == new
        assert deployment.version_served(before, replica) == expected
    if fixed:
        assert all(engine.loads > 2 for engine in deployment.engines)
