# Sampler stability info & replay

Spindle captures sampler-side stability info (MoE expert routes, sampling masks,
and normalized support log probabilities) on the rollout replica sidecar and
stores it server-side keyed by `sequence_id`. Training requests reference those
sequences by provenance (`Datum.with_provenance`) without passing replay tensors
through the client RPC hot path.

## Stock Tinker SDK vs. `spindle.tinker`

- **Stock Tinker SDK (`tinker`)**: anything in the upstream Tinker SDK works out
  of the box. Pass `record_stability_info=True` when creating a `SamplingClient`
  (or via `TrainingClient.save_weights_and_get_sampling_client`) to record the
  deployment recipe's `"default"` fields. If the recipe has no `"default"`
  fields enabled, the sample call fails fast with HTTP 400 (listing any
  `"allowed"` fields).
- **Spindle-exclusive captures (`spindle.tinker`)**: pass
  `record_stability_info=StabilityInfo(...)` (or a `dict`) to strictly opt into
  only the fields you request (`routed_experts`, `sampling_mask`,
  `sampling_probabilities`) using `spindle.tinker` (`ServiceClient`,
  `TrainingClient`, `SamplingClient`, or the standalone
  `create_sampling_client` / `save_weights_and_get_sampling_client` builders).
  Omitted or `None` fields are not recorded and never piggyback on other
  `"default"` fields in the recipe.

## Recipe configuration

Deployments control which fields may be captured via `BaseConfig.stability_info`:

```python
stability_info = {
    "routed_experts": "allowed",          # "off" | "allowed" | "default"
    "sampling_mask": "default",           # "off" | "allowed" | "default"
    "sampling_probabilities": "allowed",  # implies sampling_mask
    "sampling_probabilities_mode": "auto",  # "auto" | "support" | "top_k"
    "sampling_mask_top_k": 64,            # optional implicit top_k cap (support mode only)
    "ttl_seconds": 86400,                 # retention inside a live session (24h default)
}
```

### Filtered vs. unfiltered score centering

Score centering (`score_centered`, `score_centered_tis`, `score_centered_mis`)
supports two sampling regimes without altering `SamplingParams`:

- **Unfiltered (`top_k == -1`, `top_p == 1.0`, `temperature >= 1e-6`)**: captures
  each token's top-32 behavior probabilities and chosen-token logprob
  (`sampling_probabilities_mode="top_k"`), stores `format_version=3`
  (`sampling_mask_partial=True`), and trains with head+tail score centering
  (`loss_fn_config["head_tail"] = 1.0`) via Miles's `score_centering` module.
- **Filtered (`top_k >= 1` or `top_p < 1.0` or greedy `temperature < 1e-6`)**:
  captures the exact realized support (`sampling_probabilities_mode="support"`)
  and requires greedy sampling or bounded `top_k` (`1..4096`). Filtered
  sampling cannot use `sampling_probabilities_mode="top_k"` because head+tail
  normalizes over the full vocabulary.

With `sampling_probabilities_mode="auto"` (the recipe default when
`sampling_mask_top_k` is unset), `/api/v1/asample` selects `"top_k"` for
unfiltered requests and `"support"` for bounded filtered requests, failing fast
with HTTP 400 on unbounded `top_p < 1.0`.

On speculative pools, including Loom, `"auto"` always selects `"support"`.
The `"top_k"` capture mode is unavailable. Use greedy sampling or a bounded
`top_k` (`1..4096`) for probability capture. Set `min_p=0` when recording
sampling masks or probabilities on these pools.

Complete and partial captures cannot be mixed in one `forward_backward` call,
and `head_tail=1` is rejected on complete support captures.

Default importance-sampling bounds are `mis_low=0.2, mis_high=5.0` for `mis` and
`score_centered_mis` (override via `loss_fn_config`, e.g. `{"mis_low": 0.5,
"mis_high": 5.0}` to match arXiv:2609.20807 Table 1) and `tis_clip=2.0` for
`score_centered_tis`.

| Recipe policy | Bare `record_stability_info=True` | `StabilityInfo(field=True)` | `StabilityInfo` field omitted (`None`) or `False` |
| --- | --- | --- | --- |
| `off` | Not recorded (HTTP 400 if no field is `default`) | Sample call fails (HTTP 400) | Not recorded |
| `allowed` | Not recorded (HTTP 400 if no field is `default`) | Recorded | Not recorded |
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
        *(
            [
                tinker.SampledProvenanceSpan(
                    sequence_id=sequence.sequence_id,
                    offset=0,
                    length=len(sequence.tokens) - 1,
                )
            ]
            if len(sequence.tokens) > 1
            else []
        ),
    ],
    loss_fn_inputs=[
        *(
            [
                tinker.PromptProvenanceSpan(
                    sequence_id=sequence.sequence_id,
                    offset=1,
                    length=len(prompt_tokens) - 1,
                )
            ]
            if len(prompt_tokens) > 1
            else []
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
