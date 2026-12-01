"""Figures for the MiniMax-H3 LoRA smoke: python scripts/minimax_h3_lora_plots.py <results_dir> <out_dir>."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, VERMILLION, PURPLE = "#0072B2", "#E69F00", "#D55E00", "#CC79A7"
H200_GIB = 141
STILLHOUSE_3S = (3, 15.3, 82.0)


def rows(results: Path, table: str, run: str | None = None) -> list[dict[str, str]]:
    found = []
    for path in sorted((results / table).glob("*.csv")):
        with path.open() as handle:
            found.extend(csv.DictReader(handle))
    return [row for row in found if run is None or row.get("run") == run]


def smooth(values: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width)
    return np.convolve(values, kernel, "same") / np.convolve(
        np.ones_like(values), kernel, "same"
    )


def step_and_memory(results: Path, run: str, out: Path) -> None:
    data = rows(results, "h3_lora_step", run)
    ok = [row for row in data if row["status"] == "ok"]
    failed = [row for row in data if row["status"] != "ok"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    seconds = [int(row["clip_s"]) for row in ok]
    left.plot(
        seconds,
        [float(row["s_per_step"]) for row in ok],
        "-o",
        color=BLUE,
        label="Spindle backend (this work)",
    )
    left.plot(
        *STILLHOUSE_3S[:2],
        "s",
        color=ORANGE,
        markersize=9,
        label="stillhouse trainer, same GPU",
    )
    for row in failed:
        left.axvline(int(row["clip_s"]), color=VERMILLION, linestyle=":")
        left.annotate(
            "out of memory",
            (int(row["clip_s"]), left.get_ylim()[1] * 0.9),
            color=VERMILLION,
            ha="right",
        )
    left.set(
        xlabel="clip length (seconds of 768p video)",
        ylabel="seconds per training step",
        title="Step time",
    )
    right.plot(
        [int(row["clip_s"]) for row in ok],
        [float(row["peak_mem_gb"]) for row in ok],
        "--o",
        color=PURPLE,
        label="peak GPU memory",
    )
    for row in failed:
        right.plot(
            int(row["clip_s"]),
            float(row["peak_mem_gb"]),
            "x",
            color=VERMILLION,
            markersize=10,
            label="peak before out of memory",
        )
    right.plot(
        STILLHOUSE_3S[0],
        STILLHOUSE_3S[2],
        "s",
        color=ORANGE,
        markersize=9,
        label="stillhouse trainer, same GPU",
    )
    right.axhline(H200_GIB, color="white", linestyle=":", label="H200 capacity")
    right.set(
        xlabel="clip length (seconds of 768p video)",
        ylabel="GiB",
        title="Peak GPU memory",
    )
    for axis in (left, right):
        axis.legend(loc="upper left")
        axis.grid(alpha=0.2)
    fig.suptitle("MiniMax-H3 rank-32 LoRA training on one H200")
    fig.tight_layout()
    fig.savefig(out / "h3_step_memory.png", dpi=150)


def request_overhead(results: Path, run: str, out: Path) -> None:
    data = [row for row in rows(results, "h3_lora_step", run) if row["status"] == "ok"]
    labels = [f"{row['clip_s']} s clip" for row in data]
    decode = np.array([float(row["ingress_decode_s"]) for row in data])
    transport = np.array(
        [
            float(row["transport_encode_s"]) + float(row["transport_decode_s"])
            for row in data
        ]
    )
    step = np.array([float(row["s_per_step"]) for row in data])
    fig, axis = plt.subplots(figsize=(7, 4))
    x = np.arange(len(data))
    axis.bar(
        x, decode, color=VERMILLION, hatch="//", label="request decode at the trainer"
    )
    axis.bar(
        x,
        transport,
        bottom=decode,
        color=ORANGE,
        hatch="..",
        label="engine to backend transport",
    )
    for index, share in enumerate((decode + transport) / step):
        axis.annotate(
            f"{share:.0%} of step",
            (x[index], decode[index] + transport[index]),
            ha="center",
            va="bottom",
        )
    axis.set_xticks(x, labels)
    axis.set(
        ylabel="seconds per request",
        title="Time spent moving one training example into the GPU worker",
    )
    axis.legend()
    axis.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(out / "h3_request_overhead.png", dpi=150)


def loss_curve(results: Path, run: str, out: Path) -> None:
    data = rows(results, "h3_lora_loss", run)
    steps = np.array([int(row["step"]) for row in data])
    loss = np.array([float(row["loss"]) for row in data])
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(steps, loss, color=BLUE, alpha=0.35, label="per step")
    axis.plot(steps, smooth(loss, 5), color=BLUE, linestyle="-", label="5-step average")
    axis.axhline(
        2.0,
        color="white",
        linestyle=":",
        label="floor: predicting zero for random targets",
    )
    axis.plot(steps[-1], loss[-1], "o", color=BLUE)
    axis.annotate(
        f"ends step {steps[-1]}",
        (steps[-1], loss[-1]),
        textcoords="offset points",
        xytext=(-10, 8),
        ha="right",
    )
    axis.set(
        xlabel="optimizer step",
        ylabel="flow-matching loss (video + audio)",
        title="Loss on one fixed synthetic 3 s example",
    )
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "h3_loss.png", dpi=150)


def main() -> None:
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    run = rows(results, "h3_lora_step")[-1]["run"]
    plt.style.use("dark_background")
    step_and_memory(results, run, out)
    request_overhead(results, run, out)
    loss_curve(results, run, out)


if __name__ == "__main__":
    main()
