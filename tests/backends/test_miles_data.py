from collections.abc import Sequence

import numpy as np
import pytest
from tinker import Datum, ModelInput, TensorData
from tinker.types import EncodedTextChunk, ImageAssetPointerChunk, ImageChunk

from spindle.backends import ForwardBatch, ForwardItem
from spindle.backends.miles_runtime.data import (
    ExpandedPrompt,
    ImagePrompt,
    _datum_row,
    prepare_batch,
)

IMAGE_TOKEN = 900
VIDEO_TOKEN = 901
TOKENS_PER_IMAGE = 3


class FakeImages:
    """Encodes every image as three tokens and fails to decode ``b"corrupt"``."""

    image_token_id = IMAGE_TOKEN
    media_token_ids = frozenset({IMAGE_TOKEN, VIDEO_TOKEN})

    def expand(
        self, prompts: Sequence[ImagePrompt]
    ) -> list[ExpandedPrompt | ValueError]:
        return [
            ValueError("Could not decode image")
            if "data:image/png;base64,Y29ycnVwdA==" in prompt.images
            else ExpandedPrompt(
                tokens=np.repeat(
                    prompt.tokens,
                    [
                        TOKENS_PER_IMAGE if token == IMAGE_TOKEN else 1
                        for token in prompt.tokens
                    ],
                ),
                image_token_counts=(TOKENS_PER_IMAGE,) * len(prompt.images),
            )
            for prompt in prompts
        ]


def image_datum(
    *chunks: EncodedTextChunk | ImageChunk | ImageAssetPointerChunk,
    targets: list[int],
) -> Datum:
    return Datum(
        model_input=ModelInput(chunks=list(chunks)),
        loss_fn_inputs={
            "target_tokens": TensorData(
                data=targets, dtype="int64", shape=[len(targets)]
            )
        },
    )


def text(*tokens: int) -> EncodedTextChunk:
    return EncodedTextChunk(tokens=list(tokens))


def image(data: bytes = b"png", expected_tokens: int | None = None) -> ImageChunk:
    return ImageChunk(data=data, format="png", expected_tokens=expected_tokens)


def cross_entropy(*data: Datum) -> ForwardBatch:
    return ForwardBatch(items=(ForwardItem("a", data),), loss_fn="cross_entropy")


@pytest.mark.parametrize(
    "datum,images,message",
    [
        (
            image_datum(text(1), image(), targets=[0, 0, 0, 2]),
            None,
            "datum 1: this deployment does not accept image inputs",
        ),
        (
            image_datum(text(1), image(expected_tokens=4), targets=[0, 0, 0, 2]),
            FakeImages(),
            "datum 1: image 0 has expected_tokens 4, but this model encodes it as 3",
        ),
        (
            image_datum(text(1), image(b"corrupt"), targets=[0, 0, 0, 2]),
            FakeImages(),
            "datum 1: Could not decode image",
        ),
        (
            image_datum(text(1, IMAGE_TOKEN), image(), targets=[0, 0, 0, 0, 2]),
            FakeImages(),
            "datum 1: model_input text contains a token reserved",
        ),
        (
            image_datum(text(1, VIDEO_TOKEN), targets=[0, 2]),
            FakeImages(),
            "datum 1: model_input text contains a token reserved",
        ),
        (
            image_datum(text(1), image(), targets=[0, 0, 0, IMAGE_TOKEN]),
            FakeImages(),
            "datum 1: the last target token cannot be a token reserved",
        ),
        (
            image_datum(
                text(1),
                ImageAssetPointerChunk.model_construct(
                    format="png", location="tinker://image"
                ),
                targets=[0, 2],
            ),
            FakeImages(),
            "datum 1: model_input chunks of type ['image_asset_pointer']",
        ),
        (
            image_datum(text(1), image(), targets=[0, 2]),
            FakeImages(),
            "datum 1: target_tokens length 2 does not match model_input length 4",
        ),
    ],
)
def test_image_request_the_trainer_cannot_run_is_rejected(
    datum: Datum, images: FakeImages | None, message: str
) -> None:
    valid = image_datum(text(1, 2), targets=[2, 3])
    with pytest.raises(ValueError, match=message.replace("[", r"\[")):
        prepare_batch(cross_entropy(valid, datum), {"a": 0}, images=images)


def test_each_request_in_a_shared_batch_keeps_its_own_image() -> None:
    first = image_datum(text(1), image(b"first"), targets=[0, 0, 0, 2])
    second = image_datum(image(b"second"), text(5), targets=[0, 0, 0, 6])
    batch = ForwardBatch(
        items=(ForwardItem("a", (first,)), ForwardItem("b", (second,))),
        loss_fn="cross_entropy",
    )

    prepared = prepare_batch(batch, {"a": 1, "b": 0}, images=FakeImages())

    assert prepared.locations == ((1, 0), (0, 0))
    rows = [row for _, row in prepared.slot_rows]
    assert [row["multimodal_inputs"]["images"] for row in rows] == [
        ["data:image/png;base64,c2Vjb25k"],
        ["data:image/png;base64,Zmlyc3Q="],
    ]
    assert [row["tokens"].tolist() for row in rows] == [
        [IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 5, 6],
        [1, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 2],
    ]


@pytest.mark.parametrize("sparse", [False, True])
def test_datum_row_owns_converted_values(sparse):
    datum = Datum(
        ModelInput.from_ints([1, 2, 3]),
        {"target_tokens": TensorData(data=[2, 3, 4], dtype="int64", shape=[3])},
    )
    datum.loss_fn_inputs["weights"] = TensorData(
        data=[0.25, 0.75] if sparse else [0.25, 0.0, 0.75],
        dtype="float32",
        shape=[3],
        sparse_crow_indices=[0, 2] if sparse else None,
        sparse_col_indices=[0, 2] if sparse else None,
    )
    original_targets = list(datum.loss_fn_inputs["target_tokens"].data)
    original_weights = list(datum.loss_fn_inputs["weights"].data)
    row = _datum_row(datum, "cross_entropy", 0)
    assert row["weights"].tolist() == [0.25, 0.0, 0.75]
    row["target_tokens"][0] = 999
    row["weights"][0] = 999
    assert datum.loss_fn_inputs["target_tokens"].data == original_targets
    assert datum.loss_fn_inputs["weights"].data == original_weights
