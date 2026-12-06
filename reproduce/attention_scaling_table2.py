"""Reproduce Appendix Table 2 or check one or more learned-log replays."""

import argparse
import csv
import json
import math
from pathlib import Path


PARAMETERS = Path(__file__).resolve().parents[1] / "results" / "attention_scaling" / "table2_parameters.csv"
EPOCHS = (50, 100)
FIELDS = ("delta", "c", "w_target", "w_non_target", "bias")


def load_parameters():
    rows = {}
    with PARAMETERS.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["epochs"]), int(row["seed"]))
            if key in rows:
                raise ValueError(f"Duplicate Table 2 condition {key}")
            rows[key] = {name: float(row[name]) for name in FIELDS}
    if rows.keys() != {(epochs, seed) for epochs in EPOCHS for seed in range(5)}:
        raise ValueError("Expected seeds 0 through 4 at both 50 and 100 epochs")
    return rows


def checkpoint_parameters(run_dir):
    # Only the checkpoint path needs PyTorch.
    import torch

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    key = (config["epochs"], config["seed"])
    model = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    if (config["alpha_mode"] != "learned_log" or model["alpha_mode"] != "learned_log" or model["target_token_ids"] != [0]
            or model["non_target_token_ids"] != [1] or model["final_target_allowed"]
            or model["optimizer_updates"] != 32 * config["epochs"]):
        raise ValueError(f"{run_dir} does not match the Table 2 model and training budget")

    state = model["state_dict"]
    query = state["query_projection.weight"].double()[:, 1]
    keys = state["key_projection.weight"].double()
    delta = torch.dot(query, keys[:, 0] - keys[:, 1]).item() / math.sqrt(model["d_head"])
    c = torch.nn.functional.softplus(state["alpha_log_scale_unconstrained"].double()).item()
    target, other = state["classifier.weight"][0].tolist()
    return key, {
        "delta": delta,
        "c": c,
        "w_target": target,
        "w_non_target": other,
        "bias": state["classifier.bias"].item(),
    }


def predicted_log10_length(delta, exponent, threshold):
    if not 0 < exponent < 1 or not 0 < threshold < 1:
        raise ValueError("Table 2 requires 0 < c * delta < 1 and 0 < threshold < 1")
    # Appendix A replaces n - 1 and n + 1 by n at the decision crossing.
    log_odds = math.log1p(-threshold) - math.log(threshold)
    return (delta + log_odds) / ((1 - exponent) * math.log(10))


def exact_log10_length(delta, exponent, threshold):
    # Bisect the exact equation in x = ln(n). Factoring n out of n +/- 1
    # keeps the calculation stable even when the crossing is far beyond 10M.
    target = delta + math.log1p(-threshold) - math.log(threshold)

    def residual(x):
        return ((1 - exponent) * x + math.log(-math.expm1(-x))
                - exponent * math.log1p(math.exp(-x)) - target)

    low, high = 0.0, 1.0
    while residual(high) < 0:
        high *= 2
    for _ in range(80):
        mid = (low + high) / 2
        if residual(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high) / (2 * math.log(10))


def report_cells(delta, c, w_target, w_non_target, bias):
    if w_target <= w_non_target:
        raise ValueError("Expected a positive classifier slope")
    threshold = -(w_non_target + bias) / (w_target - w_non_target)
    exponent = c * delta
    approx = predicted_log10_length(delta, exponent, threshold)
    exact = exact_log10_length(delta, exponent, threshold)
    if f"{approx:.1f}" != f"{exact:.1f}":
        raise ValueError(f"Crossings differ at report precision: {approx} vs {exact}")
    return (f"{delta:.2f} | {c:.3f} | {exponent:.3f} | "
            f"{threshold:.3f} | $10^{{{approx:.1f}}}$")


def print_table(run_dirs=None):
    reference = load_parameters()
    rows = reference
    if run_dirs:
        rows = {}
        for run_dir in run_dirs:
            key, measured = checkpoint_parameters(run_dir)
            if key not in reference or key in rows:
                raise ValueError(f"Unknown or duplicate Table 2 condition {key} in {run_dir}")
            differences = [
                f"{name}: reference={reference[key][name]}, replay={measured[name]}"
                for name in FIELDS if measured[name] != reference[key][name]
            ]
            if differences:
                raise SystemExit(f"Table 2 parameters differ for {key}:\n" + "\n".join(differences))
            rows[key] = measured

    print(r"| Run | Seed | $\Delta$ | $c$ | $c\Delta$ | $p^{\ast}$ | $n^{\ast}$ |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    previous = None
    for (epochs, seed), row in sorted(rows.items()):
        label = f"Learned log ({epochs}) " if epochs != previous else ""
        print(f"| {label}| {seed} | {report_cells(**row)} |")
        previous = epochs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", nargs="+", type=Path,
        help="Check replay directories against the published parameters and print their rows.",
    )
    print_table(parser.parse_args().run_dir)
