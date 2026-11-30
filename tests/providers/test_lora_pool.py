import pytest

from spindle.providers.modal import lora_pool, stitch_pool
from spindle.providers.modal.lora_pool import LoraPoolSpec


def test_lora_pool_is_shared_by_every_adapter_for_definition() -> None:
    first = LoraPoolSpec("qwen35-9b-lora-16k")
    second = LoraPoolSpec.from_dict(first.as_dict())

    assert first == second
    assert first.app_name == second.app_name
    assert first.run_id == "spindle-lora-qwen35-9b-lora-16k"
    assert first.app_name == "stitch-spindle-lora-qwen35-9b-lora-16k"
    assert (
        first.adapters_root
        == "/bulletin/stitch_adapters/spindle-lora-qwen35-9b-lora-16k"
    )
    assert first.env() == {
        "SPINDLE_LORA_POOL_APP_NAME": first.app_name,
        "SPINDLE_LORA_POOL_DEFINITION_ID": first.definition_id,
    }
    named = LoraPoolSpec("qwen35-9b-lora-16k", "my-spindle")
    assert named.run_id == "my-spindle-lora-qwen35-9b-lora-16k"
    assert named.app_name == "stitch-my-spindle-lora-qwen35-9b-lora-16k"
    assert LoraPoolSpec.from_dict(named.as_dict()) == named
    assert (
        LoraPoolSpec.from_dict({"definition_id": "old"}).app_name
        == "stitch-spindle-lora-old"
    )


def test_stop_lora_pool_delegates_to_stitch_stop_run(monkeypatch):
    calls: list[tuple[str, bool, str | None]] = []

    def fake_stop_run(run_id: str, *, clear_state: bool = True, environment=None):
        calls.append((run_id, clear_state, environment))

    monkeypatch.setenv("MODAL_ENVIRONMENT", "nan-dev")
    monkeypatch.setattr(stitch_pool, "stop_run", fake_stop_run)
    spec = LoraPoolSpec("qwen35-9b-lora-16k")
    lora_pool.stop_pool(spec)
    assert calls == [(spec.run_id, True, "nan-dev")]

    def fail_stop_run(*args, **kwargs):
        raise RuntimeError("authentication failed")

    monkeypatch.setattr(stitch_pool, "stop_run", fail_stop_run)
    with pytest.raises(RuntimeError, match="authentication failed"):
        lora_pool.stop_pool(spec)
