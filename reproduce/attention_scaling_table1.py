"""Print Table 1 for the attention scaling study in Markdown using the archived 10M-token measurements."""

import csv
from pathlib import Path
from statistics import mean, stdev


SEED_DATA = Path(__file__).resolve().parents[1] / "results" / "attention_scaling" / "table1_seeds.csv"
CONDITIONS = {
    "constant": ("Constant", (50, 100, 1000)),
    "log": ("Log", (50,)),
    "learned_log": ("Learned log", (50, 100, 200, 400)),
}


def format_stats(values, precision):
    return f"{mean(values):.{precision}f} ± {stdev(values):.{precision}f}"


def report_row(mode, label, epochs, rows):
    if sorted(int(row["seed"]) for row in rows) != list(range(5)):
        raise ValueError(f"Expected one row for each seed 0–4 in {label} ({epochs})")

    steps, = {int(row["optimizer_updates"]) for row in rows}
    accuracy, = {float(row["positive_accuracy"]) for row in rows}
    margins = [float(row["mean_delta"]) for row in rows]
    coefficient_stats = product_stats = "n/a"
    if mode == "learned_log":
        coefficients = [float(row["learned_alpha_coefficient"]) for row in rows]
        products = [c * delta for c, delta in zip(coefficients, margins, strict=True)]
        coefficient_stats = format_stats(coefficients, 3)
        product_stats = format_stats(products, 2)

    return [
        f"{label} ({epochs})",
        str(steps),
        format_stats(margins, 1),
        coefficient_stats,
        product_stats,
        format_stats([float(row["mean_empirical_target_attention"]) for row in rows], 3),
        format_stats([float(row["mean_logit_positive"]) for row in rows], 1),
        f"{accuracy:.0%}",
    ]


def main():
    with SEED_DATA.open(encoding="utf-8", newline="") as source:
        seeds = list(csv.DictReader(source))
    if len(seeds) != 40 or any(row["length"] != "10000000" for row in seeds):
        raise ValueError("Expected 40 measurements at length 10,000,000")

    print(r"| Run | Steps | $\Delta$ | $c$ | $c\Delta$ | $p_t$ | Logit | Accuracy |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mode, (label, budgets) in CONDITIONS.items():
        for epochs in budgets:
            rows = [r for r in seeds if r["alpha_mode"] == mode and int(r["epochs"]) == epochs]
            cells = report_row(mode, label, epochs, rows)
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
