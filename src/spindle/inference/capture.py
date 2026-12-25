"""SGLang stability capture for rollouts and legacy sidecar requests."""

from collections.abc import Generator
from contextlib import contextmanager

from spindle.errors import RequestRejected
from spindle.stability import (
    CapturedSequence,
    CapturePlan,
    extract_captured_sequence,
)


@contextmanager
def capture_errors() -> Generator[None, None, None]:
    """Keep worker failures distinct from transient errors polling the Modal call."""
    try:
        yield
    except ValueError as error:
        raise RequestRejected(str(error)) from error
    except Exception as error:
        raise RuntimeError("could not save stability capture") from error


def extract_capture(
    body: dict,
    prompt: list[int],
    *,
    sequence_id: str,
    session_id: str,
    temperature: float,
    plan: CapturePlan,
    num_layers: int | None,
    experts_per_token: int | None,
) -> CapturedSequence:
    meta = body.setdefault("meta_info", {})
    selected = meta.get("output_token_logprobs")
    if plan.use_output_top_logprobs:
        top = meta.pop("output_top_logprobs", None)
        if top is None or selected is None or any(not row for row in top):
            raise ValueError("sampler did not return output top logprobs")
        meta["output_token_sampling_mask"] = [
            [item[1] for item in row[:32]] for row in top
        ]
        meta["output_token_sampling_logprobs"] = [
            [item[0] for item in row[:32]] for row in top
        ]
        meta["output_token_sampling_selected_logprobs"] = [
            item["logprob"] if isinstance(item, dict) else item[0] for item in selected
        ]
    response_tokens = (
        [
            int(item["token_id"]) if isinstance(item, dict) else int(item[1])
            for item in selected
        ]
        if selected
        else [int(token) for token in body.get("output_ids") or ()]
    )
    return extract_captured_sequence(
        meta,
        prompt,
        response_tokens,
        session_id=session_id,
        sequence_id=sequence_id,
        temperature=temperature,
        plan=plan,
        num_layers=num_layers,
        experts_per_token=experts_per_token,
    )
