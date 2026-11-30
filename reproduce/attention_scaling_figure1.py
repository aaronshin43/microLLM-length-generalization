"""Draw Figure 1 for the attention scaling study from the archived measurements."""

import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})

RESULTS = Path(__file__).resolve().parents[1] / "results" / "attention_scaling"

RUN_SPECS = [
    ("constant_e50", "Constant (50)", "#0072B2", "-", "o"),
    ("constant_e100", "Constant (100)", "#E69F00", "-", "s"),
    ("constant_e1000", "Constant (1000)", "#009E73", "-", "^"),
    ("log_e50", "Log (50)", "#D55E00", "-.", "D"),
    ("learned_log_e50", "Learned log (50)", "#CC79A7", "--", "v"),
    ("learned_log_e200", "Learned log (200)", "#56B4E9", (0, (3, 2)), "X"),
]


def load_measurements():
    data = {condition: {} for condition, *_ in RUN_SPECS}
    expected = {(seed, 10**power) for seed in range(5) for power in range(1, 8)}
    with (RESULTS / "figure1_seeds.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            group = data[row["condition"]]
            key = (int(row["seed"]), int(row["length"]))
            if key in group:
                raise ValueError(f"Duplicate seed and length in {row['condition']}: {key}")
            group[key] = row
    for condition, group in data.items():
        if group.keys() != expected:
            raise ValueError(f"Expected seeds 0–4 and seven evaluation lengths for {condition}")
    return data


def series(group, column):
    lengths = sorted({length for seed, length in group})
    means, stds = [], []
    for length in lengths:
        values = [float(group[seed, length][column]) for seed in range(5)]
        means.append(statistics.mean(values))
        stds.append(statistics.stdev(values))
    return lengths, means, stds


def plot_panel(ax, data, key, ylabel, title, *, clip01=False, zero_line=False):
    for run, display_label, color, linestyle, marker in RUN_SPECS:
        lengths, means, stds = series(data[run], key)
        lo = [m - s for m, s in zip(means, stds)]
        hi = [m + s for m, s in zip(means, stds)]
        if clip01:
            lo = [max(0.0, v) for v in lo]
            hi = [min(1.0, v) for v in hi]
        ax.plot(
            lengths,
            means,
            marker=marker,
            color=color,
            label=display_label,
            linewidth=1.25,
            markersize=3.4,
            markeredgecolor="white",
            markeredgewidth=0.35,
            linestyle=linestyle,
        )
        ax.fill_between(lengths, lo, hi, color=color, alpha=0.12, linewidth=0)
    if zero_line:
        ax.axhline(0.0, color="#404040", linewidth=0.85, linestyle=(0, (4, 2)))
    ax.set_xscale("log")
    ax.set_ylabel(ylabel, fontsize=8.2)
    ax.set_title(title, fontsize=8.4, pad=5)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#D8D8D8", linewidth=0.55)
    ax.grid(False, which="minor")
    ax.tick_params(axis="both", which="major", labelsize=7, width=0.7, length=3)
    ax.tick_params(axis="x", which="minor", width=0.55, length=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    if clip01:
        ax.set_ylim(-0.03, 1.03)


def plot_combined(data):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.9), sharex=True)
    plot_panel(
        axes[0],
        data,
        "mean_empirical_target_attention",
        "$p_t(n)$",
        "(a) Target attention",
        clip01=True,
    )
    plot_panel(
        axes[1],
        data,
        "mean_logit_positive",
        "$z(n)$",
        "(b) Positive-example logit",
        zero_line=True,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.supxlabel("Sequence length $n$", fontsize=8.2, y=0.155)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        fontsize=6.5,
        frameon=False,
        handlelength=2.6,
        handletextpad=0.55,
        columnspacing=1.15,
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.89, bottom=0.315, wspace=0.24)

    fig.savefig(RESULTS / "figure1.pdf", bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    fig.savefig(RESULTS / "figure1.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    plot_combined(load_measurements())
