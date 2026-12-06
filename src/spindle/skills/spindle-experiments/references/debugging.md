# Debugging

## Startup

- HTTP 408 on sampling = replicas not ready; clears on its own.
- First `forward_backward` pays scheduling + boot + model load + compile.
- Find the dominant phase from `spindle_startup_mark` logs (command in monitoring.md). Fixes: `queue_s`/boot → capacity or `min_containers > 0`; model load → expected once; `first_forward_backward_done` → compile. A startup failure pauses new starts 5 min; `spindle deployment retry` clears it.
- Warmup failure on a scoped run can be an incomplete assets cache: an interrupted download leaves config/tokenizer but missing weight shards; verify all indexed files.

## Throughput

- Idle trainer is still billed. Causes: too few replicas (raise `max_containers`; keep `min_containers` warm for sync bursts), lockstep sync clients, not submitting futures before awaiting.
- Publication stalls: FFT delta size grows with LR; LoRA allows one in-flight publication per adapter. Check `spindle.trainer.capture.*`/`persist.*` spans.
- Profile where a step's GPU time goes: [profiling.md](profiling.md).
- Under-populated tenancy is the common cost bug; see the client-scaling table in [docs/multi-lora.md](https://github.com/modal-projects/spindle/blob/main/docs/multi-lora.md).

## Numerics

- Train and sample kernels differ; small logprob drift is expected. Compare like the SWE-Gym mean/mean-abs logprob-diff plots before declaring a bug.
- Stability capture / replay (Miles LoRA): enable fields in `BaseConfig.stability_info`, request capture with `record_stability_info` via stock Tinker SDK or `spindle.tinker`, and pass provenance spans via `Datum.with_provenance(...)`. Captures are session-scoped and fetched asynchronously on the trainer. Router replay needs `sglang_cfg["enable_return_routed_experts"] = True` and `miles_cfg["cli_options"]["use_rollout_routing_replay"] = True`.
- Deterministic training: see the `spindle` skill's multi-lora.md. Known nondeterminism: FA3 backward kernel, unordered grad accumulation across packed microbatches.

## Recovery

Mechanics live in the `spindle` skill's weights.md (replacement clients, `model_lost` handle invalidation, scope rules, timeout uncertainty).

## Errors

Status/error-string mapping: `ERROR_STATUSES` in `spindle/control_plane/http.py`; engine-level handlers in `spindle/engine/http.py`.

- `ModelLost` (`model_lost`): replace the client from a checkpoint (weights.md in `spindle` skill).
- `EngineSaturated` (`saturated`): the trainer is draining or its operation buffer is full; back off and retry.
- Model creation pending with `all trainer slots for <model> are in use`: every trainer for the recipe is full and at `trainer_max_instances`. It is placed when a slot frees, oldest waiter first, with no time limit. Check `GET /api/v1/spindle/queues`.
- `SequenceConflict` (`conflict`): regenerate seq ids; duplicated or resubmitted operation.
- `RecordUnavailable` (`conflict`): check object state, e.g. checkpoint metadata.
- `RecordNotFound` (`not_found`): verify model_id and paths.
- `invalid_request`: datum shapes, parameterization, `rollout` on a non-FFT client, or a non-`adamw` optimizer.
- `engine_unreachable`: retry; persistent means the trainer is down.
- `internal`: report the `error_id` with server logs.
- `BackendFailed`: backend unusable; terminate and recover from a checkpoint.
- `retrieve_future` pending returns `try_again` with `queue_state` `active`/`starting`; a retryable lost future returns `request_lost`, resubmit the operation.
- A second model in a scope is rejected with `a training model is already active in this deployment`.
- `unauthorized`: `TINKER_API_KEY` does not match the `spindle-api` secret.
