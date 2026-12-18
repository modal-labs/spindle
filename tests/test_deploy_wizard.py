from concurrent.futures import Future
from types import SimpleNamespace

import modal
import pytest
import questionary
from rich.console import Console

from spindle import deploy_wizard


def test_bundled_presets_keep_one_config_per_model_mode_context_and_backend() -> None:
    presets = deploy_wizard.bundled_presets()
    keys = [(p.model, p.mode, p.context, p.backend) for p in presets]
    names = {p.name for p in presets}
    assert len(keys) == len(set(keys))
    assert "qwen35-9b-lora-16k" in names
    assert "qwen35-9b-lora-16k-single" not in names


def test_pick_uses_the_shortest_context_that_fits():
    presets = deploy_wizard.bundled_presets()
    model = "Qwen/Qwen3.5-9B-Base"
    assert (
        deploy_wizard.pick(presets, model, "lora", 16_384).name == "qwen35-9b-lora-16k"
    )
    assert (
        deploy_wizard.pick(presets, model, "lora", 32_768).name == "qwen35-9b-lora-64k"
    )
    assert (
        deploy_wizard.pick(presets, model, "lora", 262_144).name == "qwen35-9b-lora-64k"
    )


@pytest.mark.parametrize(
    ("model", "context", "backend", "expected"),
    [
        ("openai/gpt-oss-20b", 32_768, "loom", "gpt-oss-20b-lora-32k-loom"),
        ("Qwen/Qwen3.5-9B", 16_384, "loom", "qwen35-9b-instruct-lora-32k-loom"),
        ("Qwen/Qwen3.5-4B", 32_768, None, "qwen35-4b-lora-32k"),
        ("openai/gpt-oss-20b", 65_536, None, "gpt-oss-20b-lora-64k"),
        ("Qwen/Qwen3.5-35B-A3B", 32_768, None, "qwen35-35b-a3b-fft-64k"),
    ],
)
def test_interactive_backend_selection(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    context: int,
    backend: str | None,
    expected: str,
) -> None:
    def checkbox(
        message: str, choices: list[questionary.Choice], **kwargs: object
    ) -> SimpleNamespace:
        if "models" in message:
            return SimpleNamespace(ask=lambda: [model])
        return SimpleNamespace(ask=lambda: [c.value for c in choices if c.checked])

    def select(
        message: str,
        choices: list[questionary.Choice],
        default: str | int,
        **kwargs: object,
    ) -> SimpleNamespace:
        if isinstance(default, int):
            return SimpleNamespace(ask=lambda: context)
        assert default == "miles"
        assert {choice.value for choice in choices} == {"miles", "loom"}
        assert context <= 32_768
        return SimpleNamespace(ask=lambda: backend or default)

    served = Future()
    served.set_result([])
    monkeypatch.setattr(deploy_wizard, "check_served", lambda *args: served)
    monkeypatch.setattr(deploy_wizard, "check_setup", lambda *args: None)
    monkeypatch.setattr(questionary, "checkbox", checkbox)
    monkeypatch.setattr(questionary, "select", select)
    monkeypatch.setattr(
        questionary,
        "confirm",
        lambda *args, **kwargs: SimpleNamespace(ask=lambda: True),
    )
    chosen = deploy_wizard.choose(Console(width=160), "spindle", None)
    assert deploy_wizard.deploy_command(chosen) == f"spindle deploy {expected}"


def test_default_backend_survives_a_tighter_loom_context() -> None:
    presets = [
        p for p in deploy_wizard.bundled_presets() if p.name != "gpt-oss-20b-lora-32k"
    ]
    chosen = deploy_wizard.pick(presets, "openai/gpt-oss-20b", "lora", 32_768)
    assert chosen.name == "gpt-oss-20b-lora-64k"


def test_models_are_grouped_by_provider_smallest_trainer_first():
    presets = deploy_wizard.bundled_presets()
    models = deploy_wizard.models_by_provider(presets)
    providers = list(dict.fromkeys(deploy_wizard.provider(model) for model in models))
    assert providers == list(deploy_wizard.PROVIDER_ORDER)
    for name in providers:
        smallest = [
            min(p.trainer_gpu_count for p in presets if p.model == model)
            for model in models
            if deploy_wizard.provider(model) == name
        ]
        assert smallest == sorted(smallest)


def test_models_with_lora_and_full_offer_both_modes():
    presets = deploy_wizard.bundled_presets()
    assert deploy_wizard.modes_for(presets, "Qwen/Qwen3.5-4B") == ["lora", "full"]
    assert deploy_wizard.modes_for(presets, "Qwen/Qwen3.6-27B") == ["full"]


def test_progress_reports_the_total_deploy_time():
    console = Console(record=True, width=120)
    steps = [("Trainer    a", lambda: None), ("API server", lambda: None)]
    deploy_wizard.deploy_with_progress(console, steps, retry_command="spindle deploy a")
    assert "Deployed in 0s" in console.export_text()


def test_progress_runs_every_step_before_waiting_on_background_work():
    console = Console(record=True, width=120)
    order = []
    building = Future()

    def deploy_frontend():
        order.append(("frontend", building.done()))
        building.set_result(None)

    steps = [
        ("Trainer    a", lambda: order.append("trainer")),
        ("API server", deploy_frontend),
    ]
    deploy_wizard.deploy_with_progress(
        console, steps, [("Sampler image", building)], retry_command="spindle deploy a"
    )
    assert order == ["trainer", ("frontend", False)]
    assert "Sampler image" in console.export_text()


def test_progress_only_warns_when_background_work_fails():
    console = Console(record=True, width=120)
    building = Future()
    building.set_exception(RuntimeError("image build failed"))
    ran = []
    steps = [("Trainer    a", lambda: None), ("API server", lambda: ran.append(1))]
    deploy_wizard.deploy_with_progress(
        console,
        steps,
        [("Sampler image", building)],
        retry_command="spindle deploy a",
    )
    output = console.export_text()
    assert ran == [1]
    assert "Sampler image failed: image build failed" in output
    assert "builds it instead" in output
    assert "Deployed in" in output


def test_format_duration():
    assert deploy_wizard.format_duration(8.4) == "8s"
    assert deploy_wizard.format_duration(125) == "2m 05s"


def test_model_titles_drop_the_provider_prefix():
    presets = deploy_wizard.bundled_presets()
    title = deploy_wizard.model_title(presets, "Qwen/Qwen3.5-9B", width=12)
    assert title.startswith("Qwen3.5-9B  ")


def test_unresponsive_frontend_names_the_app_to_stop():
    console = Console(record=True, width=160)
    presets = deploy_wizard.bundled_presets()
    chosen = [deploy_wizard.pick(presets, "Qwen/Qwen3.5-9B-Base", "lora", 16_384)]
    deploy_wizard.show_plan(
        console, chosen, 16_384, None, deploy_wizard.stop_command("spindle", "dev")
    )
    assert "spindle stop --app spindle --env dev" in console.export_text()
    assert deploy_wizard.stop_command("spindle", None) == "spindle stop --app spindle"


def test_plan_says_unpicked_configs_keep_serving():
    console = Console(record=True, width=160)
    presets = deploy_wizard.bundled_presets()
    chosen = [deploy_wizard.pick(presets, "Qwen/Qwen3.5-9B-Base", "lora", 16_384)]
    stop = deploy_wizard.stop_command("spindle", "dev")
    deploy_wizard.show_plan(console, chosen, 16_384, ["other-recipe"], stop)
    output = console.export_text()
    assert "Already deployed and kept serving: other-recipe" in output
    assert "stop being served" not in output


def test_setup_check_lists_every_missing_secret_with_a_fix(monkeypatch):
    present = {"spindle-api": {"TINKER_API_KEY"}, "huggingface-secret": {"OTHER"}}

    class FakeSecret:
        def __init__(self, name, keys):
            self.name, self.keys = name, keys

        def hydrate(self):
            if self.name not in present:
                raise modal.exception.NotFoundError("missing")
            missing = set(self.keys) - present[self.name]
            if missing:
                raise modal.exception.ConflictError(
                    f"Secret is missing key(s): {', '.join(sorted(missing))}"
                )

    monkeypatch.setattr(
        modal.Secret,
        "from_name",
        lambda name, environment_name=None, required_keys=(): FakeSecret(
            name, required_keys
        ),
    )
    console = Console(record=True, width=160)
    with pytest.raises(deploy_wizard.SetupIncomplete):
        deploy_wizard.check_setup(console, "dev")
    output = console.export_text()
    assert "spindle-proxy · MODAL_PROXY_TOKEN_ID, MODAL_PROXY_TOKEN_SECRET" in output
    assert "(not found)" in output
    assert "missing key(s): HF_TOKEN" in output
    assert "modal secret create huggingface-secret HF_TOKEN=hf_..." in output
    assert "modal secret create spindle-api" not in output


def test_setup_check_passes_when_every_secret_exists(monkeypatch):
    class PresentSecret:
        def hydrate(self):
            pass

    monkeypatch.setattr(modal.Secret, "from_name", lambda *a, **k: PresentSecret())
    console = Console(record=True, width=160)
    deploy_wizard.check_setup(console, None)
    assert "✗" not in console.export_text()
