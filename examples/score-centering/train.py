# Requires a deployed recipe with stability_info allowing sampling_mask and sampling_probabilities (and top_k=64).
from __future__ import annotations

import os

import tinker
from tinker import types

from spindle.tinker import StabilityInfo, save_weights_and_get_sampling_client

BASE_MODEL = "Qwen/Qwen3.5-9B"
TIMEOUT = 60 * 60


def main() -> None:
    service = tinker.ServiceClient(
        base_url=os.environ["TINKER_BASE_URL"],
        api_key=os.environ["TINKER_API_KEY"],
    )
    training = service.create_lora_training_client(base_model=BASE_MODEL)
    tokenizer = training.get_tokenizer()
    prompt = tokenizer.encode(
        "What is 2 + 2? Answer with only the number.",
        add_special_tokens=True,
    )
    sampling = save_weights_and_get_sampling_client(
        training,
        record_stability_info=StabilityInfo(sampling_probabilities=True),
    )
    sequence = (
        sampling.sample(
            types.ModelInput.from_ints(prompt),
            1,
            types.SamplingParams(max_tokens=16, temperature=1.0, top_p=0.95, top_k=64),
        )
        .result(timeout=TIMEOUT)
        .sequences[0]
    )
    if not sequence.tokens:
        raise RuntimeError("sampling returned no tokens")
    response_text = tokenizer.decode(sequence.tokens)
    reward = 1.0 if "4" in response_text else -1.0
    tokens = prompt + list(sequence.tokens)
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "advantages": [0.0] * (len(prompt) - 1) + [reward] * len(sequence.tokens),
        },
    ).with_provenance(
        model_input=[
            tinker.PromptProvenanceSpan(
                sequence_id=sequence.sequence_id, offset=0, length=len(prompt)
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
                        length=len(prompt) - 1,
                    )
                ]
                if len(prompt) > 1
                else []
            ),
            tinker.SampledProvenanceSpan(
                sequence_id=sequence.sequence_id,
                offset=0,
                length=len(sequence.tokens),
            ),
        ],
    )
    forward = training.forward_backward([datum], "score_centered_mis")
    optimizer = training.optim_step(types.AdamParams(learning_rate=1e-5))
    print(f"response: {response_text!r}")
    print(f"reward: {reward}")
    print(f"training metrics: {forward.result(timeout=TIMEOUT).metrics}")
    print(f"optimizer metrics: {optimizer.result(timeout=TIMEOUT).metrics}")


if __name__ == "__main__":
    main()
