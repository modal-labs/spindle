import importlib
import importlib.util
import builtins
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest


class FakeDist:
    """``torch.distributed`` stand-in whose collectives really synchronize ranks.

    Ranks run concurrently and every collective waits for the whole world, so a
    rank that takes a different path through ``_sync_checkpoint_volume`` breaks
    the barrier instead of quietly passing a sequential simulation.
    """

    timeout = 5.0

    def __init__(self, identities: list[str]) -> None:
        self.identities = identities
        self.world_size = len(identities)
        self._ranks = threading.local()
        self._barrier = threading.Barrier(self.world_size, timeout=self.timeout)
        self._gathered: dict[int, object] = {}
        self.groups: list[object] = []

    def run_ranks(self, target) -> list:
        """Run ``target`` on every rank at once and return one future per rank."""

        def run(rank):
            self._ranks.rank = rank
            return target(rank)

        with ThreadPoolExecutor(max_workers=self.world_size) as pool:
            return [pool.submit(run, rank) for rank in range(self.world_size)]

    def identity(self) -> str:
        return self.identities[self.get_rank()]

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def get_rank(self, group=None) -> int:
        return self._ranks.rank

    def get_world_size(self, group=None) -> int:
        return self.world_size

    def barrier(self, group=None) -> None:
        self.groups.append(group)
        self._barrier.wait()

    def all_gather_object(self, output: list, obj, group=None) -> None:
        self.groups.append(group)
        self._gathered[self.get_rank()] = obj
        self._barrier.wait()
        output[:] = [self._gathered[rank] for rank in range(self.world_size)]
        self._barrier.wait()


def _module(monkeypatch, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child_name = name.rpartition(".")
    if parent_name:
        parent = sys.modules.get(parent_name) or _module(monkeypatch, parent_name)
        setattr(parent, child_name, module)
    return module


def _distributed_actor(monkeypatch, identities: list[str], via_task_id: bool = True):
    """Load the actor against a concurrent fake world of node ``identities``.

    Ranks share a process, so the per-rank ``MODAL_TASK_ID`` and hostname are
    resolved from the calling thread's rank rather than from the environment.
    """
    _load_actor(monkeypatch)
    volumes = sys.modules["spindle.backends.miles_runtime.volumes"]
    fake_dist = FakeDist(identities)
    volumes.dist = fake_dist

    class Environ:
        @staticmethod
        def get(key, default=None):
            if key == "SPINDLE_CHECKPOINT_VOLUME":
                return "ckpt"
            if key == "MODAL_TASK_ID" and via_task_id:
                return fake_dist.identity()
            return default

    monkeypatch.setattr(volumes, "os", types.SimpleNamespace(environ=Environ))
    monkeypatch.setattr(
        volumes.socket,
        "gethostname",
        (lambda: "modal") if via_task_id else fake_dist.identity,
    )
    return volumes, fake_dist


def _load_actor(monkeypatch):
    importlib.import_module("spindle.backends.miles_runtime")
    # These need real torch; import them before torch is stubbed below.
    importlib.import_module("spindle.backends.miles_runtime.replay_data")
    importlib.import_module("spindle.backends.score_centering")
    importlib.import_module("spindle.backends.miles_runtime.moe_permute")
    importlib.import_module("spindle.backends.miles_runtime.out_of_memory")
    importlib.import_module("spindle.backends.miles_runtime.native_checkpoint")
    importlib.import_module("spindle.backends.stitch_adapters")
    monkeypatch.delitem(
        sys.modules, "spindle.backends.miles_runtime.actor_shared", raising=False
    )
    _module(monkeypatch, "modal")
    torch = _module(monkeypatch, "torch")
    _module(monkeypatch, "torch.distributed")
    _module(monkeypatch, "torch.distributed.constants").default_pg_timeout = timedelta(
        minutes=30
    )
    train_actor = _module(monkeypatch, "miles.ray.train_actor")
    train_actor.init_gloo_group = lambda: None
    _module(monkeypatch, "miles.utils.distributed_utils").GLOO_GROUP = None
    megatron_bridge = _module(monkeypatch, "megatron.bridge")
    megatron_bridge.AutoBridge = type("AutoBridge", (), {})
    _module(monkeypatch, "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model")
    _module(monkeypatch, "miles_plugins.models.qwen3_vl")
    _module(monkeypatch, "megatron.core").dist_checkpointing = types.ModuleType(
        "megatron.core.dist_checkpointing"
    )
    _module(monkeypatch, "megatron.core.dist_checkpointing")
    _module(monkeypatch, "megatron.core.parallel_state")

    fsdp_actor = _module(monkeypatch, "miles.backends.fsdp_utils.actor")
    megatron_actor = _module(monkeypatch, "miles.backends.megatron_utils.actor")
    megatron_model = _module(monkeypatch, "miles.backends.megatron_utils.model")
    megatron_model.get_batch = lambda *args, **kwargs: {}
    megatron_model.get_packed_seq_params = lambda *args, **kwargs: None
    megatron_model.finalize_model_grads_with_empty_cache = lambda *args, **kwargs: None
    checkpoint = _module(monkeypatch, "miles.backends.megatron_utils.lora.checkpoint")
    lora_model = _module(monkeypatch, "miles.backends.megatron_utils.lora.model")
    lora_model.run_forward_backward = lambda *args, **kwargs: None
    lora_model.run_forward_backward_pass = lambda *args, **kwargs: None
    lora_model.aggregate_train_losses = lambda *args, **kwargs: {}
    _module(
        monkeypatch, "miles.backends.training_utils.replay_data"
    ).fill_replay_data = lambda **kwargs: None
    replay_base = _module(monkeypatch, "miles.utils.replay_base")
    replay_base.routing_replay_manager = types.SimpleNamespace()
    replay_base.all_replay_managers = []
    lora_actor = _module(monkeypatch, "miles.backends.megatron_utils.lora.actor")
    lora_actor.MultiLoRATrainRayActor = type("MultiLoRATrainRayActor", (), {})
    training_cp_utils = _module(monkeypatch, "miles.backends.training_utils.cp_utils")
    training_cp_utils.get_logits_and_tokens_offset_with_cp = lambda *args: None
    training_cp_utils.slice_log_prob_with_cp = lambda *args: None
    training_data = _module(monkeypatch, "miles.backends.training_utils.data")
    training_loss = _module(monkeypatch, "miles.backends.training_utils.loss")
    training_mm_data = _module(monkeypatch, "miles.backends.training_utils.mm_data")
    checkpoint_io = _module(monkeypatch, "miles.backends.training_utils.checkpoint_io")
    checkpoint_io.write_checkpoint_dir = lambda *args, **kwargs: None
    snapshot_publisher = _module(
        monkeypatch, "miles.backends.training_utils.weight_update.snapshot_publisher"
    )
    snapshot_publisher.write_checkpoint_dir = checkpoint_io.write_checkpoint_dir
    checkpoint.write_checkpoint_dir = checkpoint_io.write_checkpoint_dir
    loss_hub = _module(monkeypatch, "miles.backends.training_utils.loss_hub")
    loss_hub.logit_processors = types.SimpleNamespace(
        get_log_probs_and_entropy=lambda *args, **kwargs: None
    )
    loss_hub.math_utils = _module(
        monkeypatch, "miles.backends.training_utils.loss_hub.math_utils"
    )
    loss_hub.tinker_losses = _module(
        monkeypatch, "miles.backends.training_utils.loss_hub.tinker_losses"
    )
    loss_hub.tinker_losses.TINKER_LOSS_FUNCTIONS = {}

    def response_chunks(logits, *, include_response_indices, **kwargs):
        return iter(())

    loss_hub.logit_processors._iter_response_chunks = response_chunks
    loss_hub.logit_processors.get_parallel_state = lambda: None
    conversion = _module(monkeypatch, "miles.ray.rollout.train_data_conversion")
    conversion._package_shards = lambda args, data, partitions: []
    for module in (training_loss, loss_hub.tinker_losses, megatron_actor, fsdp_actor):
        module.get_log_probs_and_entropy = (
            loss_hub.logit_processors.get_log_probs_and_entropy
        )
    for module in (training_data, training_mm_data, loss_hub.math_utils):
        module.slice_log_prob_with_cp = training_cp_utils.slice_log_prob_with_cp
    _module(
        monkeypatch, "miles.backends.training_utils.parallel"
    ).get_parallel_state = lambda: None
    torch.distributed = sys.modules["torch.distributed"]
    sys.modules["megatron.core"].dist_checkpointing = sys.modules[
        "megatron.core.dist_checkpointing"
    ]
    sys.modules["miles.backends.megatron_utils.lora"].checkpoint = checkpoint
    sys.modules["miles.backends.megatron_utils.lora"].actor = lora_actor
    sys.modules["miles.backends.training_utils"].checkpoint_io = checkpoint_io
    sys.modules["miles.backends.training_utils"].cp_utils = training_cp_utils
    sys.modules["miles.backends.training_utils"].data = training_data
    sys.modules["miles.backends.training_utils"].loss = training_loss
    sys.modules["miles.backends.training_utils"].mm_data = training_mm_data
    sys.modules["miles.backends.training_utils"].loss_hub = loss_hub
    sys.modules["miles.backends.fsdp_utils"].actor = fsdp_actor
    sys.modules["miles.backends.megatron_utils"].actor = megatron_actor
    sys.modules["miles.backends.megatron_utils"].model = megatron_model

    # Replay hook behavior is covered separately with its Miles interfaces.
    _module(
        monkeypatch, "spindle.backends.miles_runtime.replay"
    ).install_replay_hooks = lambda **kwargs: None
    _module(
        monkeypatch, "spindle.backends.miles_runtime.qwen3_vl_cp"
    ).install_qwen3_vl_cp_position_ids = lambda **kwargs: None
    _module(
        monkeypatch, "spindle.backends.miles_runtime.expert_lora_compat"
    ).enabled = lambda: False
    _module(monkeypatch, "spindle.backends.miles_runtime.host_syncs").install = dict

    runtime_dir = Path(__file__).parents[2] / "src/spindle/backends/miles_runtime"
    volumes_spec = importlib.util.spec_from_file_location(
        "spindle.backends.miles_runtime.volumes", runtime_dir / "volumes.py"
    )
    assert volumes_spec is not None and volumes_spec.loader is not None
    volumes = importlib.util.module_from_spec(volumes_spec)
    monkeypatch.setitem(sys.modules, "spindle.backends.miles_runtime.volumes", volumes)
    volumes_spec.loader.exec_module(volumes)
    spec = importlib.util.spec_from_file_location(
        "spindle.backends.miles_runtime._test_actor", runtime_dir / "actor.py"
    )
    assert spec is not None and spec.loader is not None
    actor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor)
    actor.volumes = volumes
    return actor


class _FakeVolume:
    """A volume whose committed state holds shards rank 0 cannot see locally."""

    def __init__(self, events: list, extra: tuple[str, ...] = ()) -> None:
        self.events = events
        self.extra = extra

    def commit(self) -> None:
        self.events.append("commit")

    def reload(self) -> None:
        raise AssertionError("a colocated engine keeps a capture file open")

    def listdir(self, path):
        return [
            types.SimpleNamespace(path=f"{path}/{name}")
            for name in ("__0_0.distcp", "__8_0.distcp", *self.extra)
        ]

    def copy_files(self, src_paths, dst_path, recursive=False) -> None:
        self.events.append(("copy", tuple(src_paths), dst_path, recursive))


def test_training_passes_keep_earlier_gradients(monkeypatch) -> None:
    _load_actor(monkeypatch)
    lora_model = sys.modules["miles.backends.megatron_utils.lora.model"]
    assert lora_model.run_forward_backward_pass.__spindle_gradient_accumulation__


@pytest.mark.parametrize("minutes, expected", [(120, 120), (10, 30)])
def test_gloo_group_waits_as_long_as_the_distributed_timeout(
    monkeypatch, minutes, expected
) -> None:
    actor = _load_actor(monkeypatch)
    groups = []
    sys.modules["torch.distributed"].new_group = lambda **kwargs: (
        groups.append(kwargs) or "gloo"
    )
    actor._use_distributed_timeout_for_gloo(minutes)
    assert sys.modules["miles.ray.train_actor"].init_gloo_group() == "gloo"
    assert groups == [{"backend": "gloo", "timeout": timedelta(minutes=expected)}]


def test_v020_native_worker_starts_without_loading_the_bridge_provider(monkeypatch):
    _load_actor(monkeypatch)
    from spindle.backends.score_centering import REPLAY_LOSSES

    old_hub = sys.modules["miles.backends.training_utils.loss_hub"]
    hub = _module(monkeypatch, "miles.backends.training_utils.loss.hub")
    hub.logit_processors = old_hub.logit_processors
    hub.math_utils = old_hub.math_utils
    hub.tinker_losses = old_hub.tinker_losses
    hub.tinker_losses._target_logprobs = lambda *args: None
    hub.tinker_losses.TINKER_LOSS_FUNCTIONS = {
        loss: (lambda *args: None) for loss in REPLAY_LOSSES
    }
    _module(
        monkeypatch, "miles.backends.training_utils.replay.data"
    ).fill_replay_data = lambda **kwargs: None
    adapter_dir = _module(
        monkeypatch, "miles.backends.training_utils.checkpoint.adapter.adapter_dir"
    )
    adapter_dir.save_adapter_dir = lambda *args, **kwargs: None
    adapter_dir.write_sampler_export = lambda *args, **kwargs: None
    adapter_state = _module(
        monkeypatch, "miles.backends.training_utils.checkpoint.adapter.adapter_state"
    )
    adapter_state.agree_on_failure_context = None
    adapter_state.is_rank0 = lambda: True
    _module(monkeypatch, "miles.utils.distributed_utils").get_gloo_group = lambda: (
        "main-gloo"
    )
    _module(monkeypatch, "miles.ray.specs.train").TRAINER_CONCURRENCY_GROUPS = {
        "default": 1
    }
    _module(monkeypatch, "miles.utils.workers.rpc.common.metadata").rpc = (
        lambda *, concurrency_group="default": lambda fn: fn
    )
    sys.modules[
        "miles.backends.megatron_utils.lora.checkpoint"
    ].LayerWiseSlotMembers = type("LayerWiseSlotMembers", (), {})
    _module(
        monkeypatch, "spindle.backends.miles_runtime.native_checkpoint"
    ).validate_adapter = None

    parent = sys.modules[
        "miles.backends.megatron_utils.lora.actor"
    ].MultiLoRATrainRayActor

    def initialize(self, args, role, **kwargs):
        self.mode = args.megatron_to_hf_mode
        return 0

    monkeypatch.setattr(parent, "init", initialize, raising=False)
    original_import = builtins.__import__

    def without_bridge(name, *args, **kwargs):
        if name.startswith("megatron.bridge") or name == "miles_plugins.models":
            raise AssertionError(f"native Spindle worker imported {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_bridge)
    path = (
        Path(__file__).parents[2] / "src/spindle/backends/miles_runtime/actor_v020.py"
    )
    spec = importlib.util.spec_from_file_location(
        "spindle.backends.miles_runtime._test_actor_v020", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "mark_actor_initialized", lambda: None)
    actor = module.SpindleMilesTrainRayActor()
    result = actor.init(
        types.SimpleNamespace(
            megatron_to_hf_mode="raw",
            backend=types.SimpleNamespace(distributed_timeout_minutes=30),
        ),
        "actor",
    )
    assert result == 0
    assert actor.mode == "raw"


def test_checkpoint_is_published_from_committed_state(monkeypatch, tmp_path) -> None:
    """Only the committed state holds every node's shards, so publish from there."""
    actor = _load_actor(monkeypatch)
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(tmp_path))
    events: list = []
    actor.volumes.modal.Volume = types.SimpleNamespace(
        from_name=lambda name: _FakeVolume(events)
    )
    sys.modules["torch.distributed"].is_available = lambda: False
    sys.modules["torch.distributed"].is_initialized = lambda: False

    def original(path, write_shards, *args, **kwargs):
        raise AssertionError("miles' rank-0 rename cannot see other nodes' shards")

    actor.checkpoint_io.write_checkpoint_dir = original
    actor._publish_checkpoints_across_nodes()
    monkeypatch.setattr(
        actor.volumes,
        "sync_checkpoint_volume",
        lambda action: events.append(("sync", action)),
    )

    path = tmp_path / "000000" / "miles"
    actor.checkpoint_io.write_checkpoint_dir(
        path,
        lambda directory: (directory / "__0_0.distcp").write_text("shard"),
        {"step": 0},
    )

    assert events == [
        ("sync", "commit"),
        "commit",
        (
            "copy",
            ("000000/_tmp_miles/__8_0.distcp",),
            "000000/miles",
            True,
        ),
        ("sync", "commit"),
    ]
    assert not (tmp_path / "000000" / "_tmp_miles").exists()


def test_publishing_leaves_rank_zero_its_own_files(monkeypatch, tmp_path) -> None:
    """A sampler snapshot is read back locally the moment it is published."""
    actor = _load_actor(monkeypatch)
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(tmp_path))
    events: list = []
    actor.volumes.modal.Volume = types.SimpleNamespace(
        from_name=lambda name: _FakeVolume(events, extra=("rank00000",))
    )
    sys.modules["torch.distributed"].is_available = lambda: False
    sys.modules["torch.distributed"].is_initialized = lambda: False
    actor.checkpoint_io.write_checkpoint_dir = lambda *args, **kwargs: None
    actor._publish_checkpoints_across_nodes()
    monkeypatch.setattr(actor.volumes, "sync_checkpoint_volume", lambda action: None)

    path = tmp_path / "sampler" / "snapshot"

    def write(directory):
        (directory / "adapter_model.safetensors").write_text("w")
        (directory / "rank00000" / "opt0_0").mkdir(parents=True)
        (directory / "rank00000" / "opt0_0" / "manifest.json").write_text("{}")

    actor.checkpoint_io.write_checkpoint_dir(path, write, None)

    assert (path / "adapter_model.safetensors").read_text() == "w"
    # Directories are copied server-side rather than through the mount.
    copies = [event for event in events if event[0] == "copy"]
    assert copies == [
        (
            "copy",
            (
                "sampler/_tmp_snapshot/__0_0.distcp",
                "sampler/_tmp_snapshot/__8_0.distcp",
                "sampler/_tmp_snapshot/rank00000",
            ),
            "sampler/snapshot",
            True,
        )
    ]


def test_a_checkpoint_missing_a_peer_shard_is_not_published(
    monkeypatch, tmp_path
) -> None:
    """A short checkpoint only fails on the resume that needs it, far too late."""
    actor = _load_actor(monkeypatch)
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(tmp_path))
    actor.volumes.modal.Volume = types.SimpleNamespace(
        from_name=lambda name: _FakeVolume([])
    )
    sys.modules["torch.distributed"].is_available = lambda: False
    sys.modules["torch.distributed"].is_initialized = lambda: False
    actor.checkpoint_io.write_checkpoint_dir = lambda *args, **kwargs: None
    actor._publish_checkpoints_across_nodes()
    monkeypatch.setattr(actor.volumes, "sync_checkpoint_volume", lambda action: None)
    monkeypatch.setattr(
        actor.volumes,
        "_written_shard_names",
        lambda tmp: {"__0_0.distcp", "__8_0.distcp"},
    )
    monkeypatch.setattr(
        _FakeVolume, "listdir", lambda self, path: []
    )  # the peer's commit never landed

    with pytest.raises(RuntimeError, match=r"__8_0\.distcp"):
        actor.checkpoint_io.write_checkpoint_dir(
            tmp_path / "000000" / "miles",
            lambda directory: (directory / "__0_0.distcp").write_text("shard"),
            None,
        )


def test_checkpoints_outside_the_volume_keep_miles_publish(monkeypatch, capsys) -> None:
    actor = _load_actor(monkeypatch)
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", "/checkpoints")
    events: list[str] = []

    def original(path, write_shards, *args, **kwargs):
        events.append("miles-publish")

    actor.checkpoint_io.write_checkpoint_dir = original
    actor.checkpoint.write_checkpoint_dir = original
    actor.snapshot_publisher.write_checkpoint_dir = original
    actor._publish_checkpoints_across_nodes()

    for module in (actor.checkpoint_io, actor.checkpoint, actor.snapshot_publisher):
        module.write_checkpoint_dir("/tmp/scratch/000000", lambda _: None)

    assert events == ["miles-publish"] * 3
    assert "reason=outside_checkpoint_root" in capsys.readouterr().out


def test_sync_checkpoint_volume_commits_once_per_node(monkeypatch) -> None:
    """Modal cluster containers share a hostname; the task id separates them."""
    actor, fake_dist = _distributed_actor(
        monkeypatch, ["ta-node0", "ta-node0", "ta-node1", "ta-node1"]
    )
    actions: list[tuple[int, str]] = []
    lock = threading.Lock()

    def volume_action(name, action):
        with lock:
            actions.append((fake_dist.get_rank(), action))

    actor._volume_action = volume_action

    futures = fake_dist.run_ranks(lambda rank: actor.sync_checkpoint_volume("commit"))

    assert [future.exception() for future in futures] == [None] * 4
    assert sorted(actions) == [(0, "commit"), (2, "commit")]


def test_committing_never_reloads_the_committing_node(monkeypatch) -> None:
    """Reloading fails outright while the colocated engine holds a capture open."""
    actor, fake_dist = _distributed_actor(monkeypatch, ["ta-node0", "ta-node1"])
    lock = threading.Lock()
    actions: list[tuple[int, str]] = []

    def volume_action(name, action):
        if action == "reload":
            raise RuntimeError("there are open files preventing the operation")
        with lock:
            actions.append((fake_dist.get_rank(), action))

    actor._volume_action = volume_action

    futures = fake_dist.run_ranks(lambda rank: actor.sync_checkpoint_volume("commit"))

    assert [future.exception() for future in futures] == [None] * 2
    assert sorted(actions) == [(0, "commit"), (1, "commit")]


def test_sync_checkpoint_volume_falls_back_to_hostnames(monkeypatch) -> None:
    actor, fake_dist = _distributed_actor(
        monkeypatch, ["head", "worker"], via_task_id=False
    )
    actions: list[tuple[int, str]] = []
    lock = threading.Lock()

    def volume_action(name, action):
        with lock:
            actions.append((fake_dist.get_rank(), action))

    actor._volume_action = volume_action

    futures = fake_dist.run_ranks(lambda rank: actor.sync_checkpoint_volume("commit"))

    assert [future.exception() for future in futures] == [None] * 2
    assert sorted(actions) == [(0, "commit"), (1, "commit")]


def test_sync_checkpoint_volume_fails_on_every_rank(monkeypatch) -> None:
    """A representative that raises must not strand the other ranks in a barrier."""
    actor, fake_dist = _distributed_actor(
        monkeypatch, ["ta-node0", "ta-node0", "ta-node1"]
    )

    def volume_action(name, action):
        if fake_dist.get_rank() == 2:
            raise OSError("volume commit failed")

    actor._volume_action = volume_action

    futures = fake_dist.run_ranks(lambda rank: actor.sync_checkpoint_volume("commit"))

    errors = [future.exception() for future in futures]
    assert all(isinstance(error, RuntimeError) for error in errors)
    assert all("volume commit failed" in str(error) for error in errors)


def test_v020_actor_concurrency_groups_checkpoint_and_sampler_publish(
    monkeypatch, tmp_path: Path
) -> None:
    _load_actor(monkeypatch)
    from spindle.backends.score_centering import REPLAY_LOSSES

    old_hub = sys.modules["miles.backends.training_utils.loss_hub"]
    hub = _module(monkeypatch, "miles.backends.training_utils.loss.hub")
    hub.logit_processors = old_hub.logit_processors
    hub.math_utils = old_hub.math_utils
    hub.tinker_losses = old_hub.tinker_losses
    hub.tinker_losses._target_logprobs = lambda *args: None
    hub.tinker_losses.TINKER_LOSS_FUNCTIONS = {
        loss: (lambda *args: None) for loss in REPLAY_LOSSES
    }
    _module(
        monkeypatch, "miles.backends.training_utils.replay.data"
    ).fill_replay_data = lambda **kwargs: None

    def fake_write_sampler_export(directory, *args, **kwargs):
        (directory / "adapter_config.json").write_text("{}")
        (directory / "adapter_model.safetensors").write_bytes(b"weights")

    adapter_dir = _module(
        monkeypatch, "miles.backends.training_utils.checkpoint.adapter.adapter_dir"
    )
    adapter_dir.save_adapter_dir = lambda *args, **kwargs: None
    adapter_dir.write_sampler_export = fake_write_sampler_export

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    adapter_state = _module(
        monkeypatch, "miles.backends.training_utils.checkpoint.adapter.adapter_state"
    )
    adapter_state.agree_on_failure_context = lambda: _NullCtx()
    adapter_state.is_rank0 = lambda: True
    _module(monkeypatch, "miles.utils.distributed_utils").get_gloo_group = lambda: (
        "main-gloo"
    )

    recorded_groups: dict[str, str] = {}

    def fake_rpc(*, concurrency_group="default"):
        def decorate(fn):
            recorded_groups[fn.__name__] = concurrency_group
            return fn

        return decorate

    _module(monkeypatch, "miles.utils.workers.rpc.common.metadata").rpc = fake_rpc
    _module(monkeypatch, "miles.ray.specs.train").TRAINER_CONCURRENCY_GROUPS = {
        "default": 1,
        "checkpoint_io": 1,
        "sampler_io": 1,
    }
    sys.modules[
        "miles.backends.megatron_utils.lora.checkpoint"
    ].LayerWiseSlotMembers = type("LayerWiseSlotMembers", (), {})

    parent = sys.modules[
        "miles.backends.megatron_utils.lora.actor"
    ].MultiLoRATrainRayActor
    parent_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        parent,
        "persist_slot_checkpoint",
        lambda self, snapshot_id, directory: (
            parent_calls.append((snapshot_id, directory)) or directory
        ),
        raising=False,
    )

    path = (
        Path(__file__).parents[2] / "src/spindle/backends/miles_runtime/actor_v020.py"
    )
    spec = importlib.util.spec_from_file_location(
        "spindle.backends.miles_runtime._test_actor_v020_async", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_SAMPLER_CAPTURE_ROOT", tmp_path / "sampler-tmp")

    assert recorded_groups == {
        "persist_slot_checkpoint": "checkpoint_io",
        "publish_sampler_snapshot": "sampler_io",
    }

    sync_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        module,
        "sync_checkpoint_volume",
        lambda action, *, group=None: sync_calls.append((action, group)),
    )

    actor = module.SpindleMilesTrainRayActor()
    actor._checkpoint_gloo_group = "ckpt-gloo"
    actor._heartbeat = types.SimpleNamespace(bump=lambda: None)
    actor.args = types.SimpleNamespace(lora_dropout=0.0)
    actor.adapter_slots = types.SimpleNamespace(
        parametrization=lambda **fields: types.SimpleNamespace(**fields),
        lora_rank=lambda slot: 8,
        targets=("q_proj",),
    )

    # 1-node persist skips worker commit; 2-node uses dedicated checkpoint_gloo_group.
    assert (
        actor.persist_slot_checkpoint("snap-1", "/ckpt/s1", cross_node=False)
        == "/ckpt/s1"
    )
    assert sync_calls == []
    assert (
        actor.persist_slot_checkpoint("snap-2", "/ckpt/s2", cross_node=True)
        == "/ckpt/s2"
    )
    assert sync_calls == [("commit", "ckpt-gloo")]
    actor.commit_checkpoint_volume()
    assert sync_calls[-1] == ("commit", "main-gloo")

    # Sampler rank mismatch or path traversal capture_id returns structured user error.
    err = actor.capture_sampler_snapshot(0, "cap-bad", {"lora_rank": 16})
    assert err is not None and err["error_category"] == "user"
    dotdot = actor.capture_sampler_snapshot(0, "..", {"lora_rank": 8})
    assert dotdot is not None and dotdot["error_category"] == "user"
    with pytest.raises(ValueError, match="invalid sampler capture id"):
        actor.publish_sampler_snapshot("..", "tenant-a", 1, str(tmp_path / "b"), None)

    # Valid sampler capture writes to tmpfs; publish sends to bulletin and deletes tmpfs.
    assert actor.capture_sampler_snapshot(0, "cap-ok", {"lora_rank": 8}) is None
    assert (tmp_path / "sampler-tmp" / "cap-ok" / "adapter_model.safetensors").is_file()
    bulletin_root = tmp_path / "bulletin"
    actor.publish_sampler_snapshot("cap-ok", "tenant-a", 1, str(bulletin_root), None)
    assert not (tmp_path / "sampler-tmp" / "cap-ok").exists()
    assert any(bulletin_root.rglob("adapter_model.safetensors"))
