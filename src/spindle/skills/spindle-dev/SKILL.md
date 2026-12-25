---
name: spindle-dev
description: Contributor guide for modifying the Spindle repo itself.
when_to_use: Changing Spindle internals (configs, backends, control plane, engine, publication, sampling), upstreaming a config fix, or writing a validation entry. Not for running training.
---

# Developing Spindle

Follow the code, test and PR rules in `AGENTS.md` at the repo root.

## Architecture

Three layers (docs/design.md):

- Control plane: stateless autoscaling web server (sessions, model placement, futures, sampling orchestration); state in Modal Dicts. `control_plane/service.py`, `providers/modal/kv.py`, `providers/modal/trainer_reconciler.py`.
- Training engine: model state + distributed backend. `engine/api.py` protocol, `engine/server.py` scheduling + batching, `engine/spmd.py` rank broadcast, `engine/backend_http.py` subprocess bridge.
- Sampling: published weights through bulletin volumes. `inference/bulletin.py` (LoRA adapters), `inference/fft_bulletin.py` (FFT deltas), `providers/modal/*_pool.py`. LoRA pools are Stitch runs: `providers/modal/stitch_pool.py` describes the run, `providers/modal/stitch_control.py` publishes adapters to it, and `inference/sglang_plugin.py` adds `inference/lora_server.py` to its SGLang. Full-weight pools use the sync code in `weight_sync/`.

Lanes: GPU ops serialize; `capture_*` runs on the GPU lane, `persist_*`/`publish_*` async off it. Backends must be lock-free: `capture_*` returns detached CPU state the persist call exclusively owns.

## Add a model config

1. Define `Config(BaseConfig)` in `src/spindle/configs/<name>.py` and export `config = Config()`. No registry is needed.
2. For Loom, follow “Bundled Loom recipes” in `AGENTS.md`. Write the entire `loom_cfg` in one `LoomConfig(...)` call. Omit parallelism settings that default to 1. Other backends can subclass a bundled config and use dotted `overrides`.
3. Set `trainer_image` and `inference_image` in the file itself. A test rejects inherited pins. Named images are frozen. To change one, add a new name and move configs to it (docs/deployment-configs.md, "Changing an image").
4. For a standard recipe, add its path to `scripts/deploy_models.sh` and run it. Keep opt-in Loom recipes out of this script and `spindle deploy --all`.
- Limits: `trainer.max_instances`, `inference.min_replicas`/`max_replicas`. Platform settings must match across the config set.
- Verify: `uv run --no-sync pytest -q` (preset resolution + JSON round-trip) and `spindle config validate`; live-check on an isolated frontend per docs/deployment-validation.md.

## Task references

- Add a backend: [add-backend.md](references/add-backend.md)
- Improve a bundled config and upstream the fix: [upstream-config.md](references/upstream-config.md)

## Validation entries

- CI (tests.yml): `uv sync --locked --python 3.13`, `pre-commit --all-files`, CPU torch 2.10.0, `uv run --no-sync pytest -q`, `uv build`; SDK matrix min/pinned/latest plus Python 3.12 with the pinned SDK. Codegolf workflow: pytest, ruff, `codegolf config`, `render.py`.
- Entry shape (docs/validation.md, lora_validation.md, scoped-e2e-results.md, deployment-validation.md): environment, PR head, hardware, workload, results, coverage limits, versions, evidence paths; confirm all apps stopped with zero containers.
- Generators: `e2e_longrlvr_*_{full,miles}.py`, `e2e_terminal_bench_*`, `run_dapo_math_spindle_full.py`, `examples/codeforces-codegolf`.
