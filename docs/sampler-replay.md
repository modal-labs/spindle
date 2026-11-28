# Sampler stability info & replay

Spindle captures sampler-side stability info (MoE expert routes, sampling masks,
and normalized support log probabilities) on the rollout replica sidecar and
stores it server-side keyed by `sequence_id`. Training requests reference those
sequences by provenance (`Datum.with_provenance`) without passing replay tensors
through the client RPC hot path.

## Stock Tinker SDK vs. `spindle.tinker`

- **Stock Tinker SDK (`tinker`)**: anything in the upstream Tinker SDK works out
  of the box. Pass `record_stability_info=True` when creating a `SamplingClient`
  (or via `TrainingClient.save_weights_and_get_sampling_client`) to record
  whatever the deployment recipe enables by default.
- **Spindle-exclusive captures (`spindle.tinker`)**: to explicitly request or
  opt out of Spindle-specific fields (`routed_experts`, `sampling_mask`,
  `sampling_probabilities`), use `spindle.tinker` (`ServiceClient`,
  `TrainingClient`, `SamplingClient`, or the standalone
  `create_sampling_client` / `save_weights_and_get_sampling_client` builders)
  with `record_stability_info=StabilityInfo(...)` (or a `dict` or `bool`).

## Recipe configuration

Deployments control which fields may be captured via `BaseConfig.stability_info`:

```python
stability_info = {
    "routed_experts": "allowed",          # "off" | "allowed" | "default"
    "sampling_mask": "default",           # "off" | "allowed" | "default"
    "sampling_probabilities": "allowed",  # implies sampling_mask
    "sampling_mask_top_k": 64,            # optional implicit top_k cap
    "ttl_seconds": 86400,                 # retention inside a live session (24h default)
}
```

| Recipe policy | Client leaves unset (`None`) | Client requests (`True`) | Client skips (`False`) |
| --- | --- | --- | --- |
| `off` | Not recorded | Sample call fails (HTTP 400) | Not recorded |
| `allowed` | Not recorded | Recorded | Not recorded |
| `default` | Recorded | Recorded | Not recorded |

For MoE router replay, also set `sglang_cfg["enable_return_routed_experts"] = True`
on the sampler and `miles_cfg["cli_options"]["use_rollout_routing_replay"] = True`
on the trainer.

## Sample and train

```python
import tinker
from tinker import types

from spindle.tinker import StabilityInfo, save_weights_and_get_sampling_client

sampler = save_weights_and_get_sampling_client(
    training,
    name="replay-step",
    record_stability_info=StabilityInfo(sampling_probabilities=True),
)
tokenizer = training.get_tokenizer()
prompt_tokens = tokenizer.encode("The capital of France is", add_special_tokens=True)
sequence = (
    sampler.sample(
        types.ModelInput.from_ints(prompt_tokens),
        1,
        types.SamplingParams(max_tokens=32, temperature=0.8, top_p=0.9, top_k=64),
    )
    .result()
    .sequences[0]
)

tokens = prompt_tokens + list(sequence.tokens)
datum = types.Datum(
    model_input=types.ModelInput.from_ints(tokens[:-1]),
    loss_fn_inputs={
        "target_tokens": tokens[1:],
        "advantages": [0.0] * (len(prompt_tokens) - 1) + [1.0] * len(sequence.tokens),
    },
).with_provenance(
    model_input=[
        tinker.PromptProvenanceSpan(
            sequence_id=sequence.sequence_id, offset=0, length=len(prompt_tokens)
        ),
        tinker.SampledProvenanceSpan(
            sequence_id=sequence.sequence_id, offset=0, length=len(sequence.tokens) - 1
        ),
    ],
    loss_fn_inputs=[
        tinker.PromptProvenanceSpan(
            sequence_id=sequence.sequence_id, offset=1, length=len(prompt_tokens) - 1
        ),
        tinker.SampledProvenanceSpan(
            sequence_id=sequence.sequence_id, offset=0, length=len(sequence.tokens)
        ),
    ],
)
forward = training.forward_backward([datum], loss_fn="score_centered_mis")
optimizer = training.optim_step(types.AdamParams(learning_rate=1e-5))
print(forward.result().metrics)
print(optimizer.result().metrics)
```

At training time, the trainer engine fetches captured sequences asynchronously
off the GPU lane, verifies session ownership and token alignment against the
provenance spans, populates `sampling_temperature` automatically, and injects
the replay tensors into `loss_fn_inputs`. Captures are session-scoped (a trainer
can only resolve sequences sampled in the same Tinker session) and expire after
their configured TTL or when the session closes.
