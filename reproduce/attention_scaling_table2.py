"""Print Appendix Table 2 using the public Table 1 data and published thresholds."""

import csv
import math

from attention_scaling_table1 import SEED_DATA


# Classifier thresholds printed in Appendix Table 2 of the DNU Lab report.
# Values are ordered by seed (0 through 4) within each training budget.
THRESHOLDS = {
    50: (0.497, 0.498, 0.496, 0.495, 0.494),
    100: (0.499, 0.499, 0.498, 0.497, 0.496),
}


def predicted_log10_length(delta, exponent, threshold):
    if not 0 < exponent < 1 or not 0 < threshold < 1:
        raise ValueError("Table 2 requires 0 < c * delta < 1 and 0 < threshold < 1")
    # Appendix A replaces n - 1 and n + 1 by n at the decision crossing.
    log_odds = math.log1p(-threshold) - math.log(threshold)
    return (delta + log_odds) / ((1 - exponent) * math.log(10))


def main():
    measurements = {}
    with SEED_DATA.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            epochs = int(row["epochs"])
            if row["alpha_mode"] != "learned_log" or epochs not in THRESHOLDS:
                continue
            key = (epochs, int(row["seed"]))
            if key in measurements or row["length"] != "10000000":
                raise ValueError(f"Expected one 10M measurement for {key}")
            measurements[key] = row

    expected = {(epochs, seed) for epochs in THRESHOLDS for seed in range(5)}
    if measurements.keys() != expected:
        raise ValueError("Expected seeds 0 through 4 for both learned-log budgets")

    print(r"| Run | Seed | $\Delta$ | $c$ | $c\Delta$ | $p^{\ast}$ | $n^{\ast}$ |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for (epochs, seed), row in sorted(measurements.items()):
        delta = float(row["mean_delta"])
        c = float(row["learned_alpha_coefficient"])
        exponent = c * delta
        threshold = THRESHOLDS[epochs][seed]
        log10_length = predicted_log10_length(delta, exponent, threshold)
        label = f"Learned log ({epochs}) " if seed == 0 else ""
        print(
            f"| {label}| {seed} | {delta:.2f} | {c:.3f} | {exponent:.3f} | "
            f"{threshold:.3f} | $10^{{{log10_length:.1f}}}$ |"
        )


if __name__ == "__main__":
    main()
