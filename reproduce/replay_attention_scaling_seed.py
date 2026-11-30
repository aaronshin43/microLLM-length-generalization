"""Train a seed-0 attention scaling condition and compare its 10M result to Table 1."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from attention_scaling_table1 import SEED_DATA


ROOT = Path(__file__).resolve().parents[1]
# Map each public mode to its runner name and Table 1 training budget.
REPLAY_MODES = {
    "constant": ("constant", 50),
    "fixed-log": ("log", 50),
    "learned-log": ("learned_log", 200),
}


def check_result(run_dir, mode="learned-log"):
    alpha_mode, epochs = REPLAY_MODES[mode]
    with SEED_DATA.open(encoding="utf-8", newline="") as source:
        reference, = (
            row for row in csv.DictReader(source)
            if (row["alpha_mode"], row["epochs"], row["seed"], row["length"])
            == (alpha_mode, str(epochs), "0", "10000000")
        )
    with (run_dir / "metrics_by_length.csv").open(encoding="utf-8", newline="") as source:
        measured, = (row for row in csv.DictReader(source) if row["length"] == reference["length"])
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    measured.update(seed=str(config["seed"]), epochs=str(config["epochs"]))
    if (measured["positive_examples"], measured["negative_examples"]) != ("25", "25"):
        raise ValueError("Expected 25 positive and 25 negative examples at 10M")

    differences = [
        f"{key}: reference={expected}, replay={measured[key]}"
        for key, expected in reference.items() if measured[key] != expected
    ]
    if differences:
        raise SystemExit("Table 1 seed row differs:\n" + "\n".join(differences))
    print(f"Exact match to Table 1: {mode} ({epochs} epochs), seed 0, 10,000,000 tokens.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=REPLAY_MODES, default="learned-log",
        help="Attention scaling condition to replay (default: %(default)s).",
    )
    mode = parser.parse_args().mode
    alpha_mode, epochs = REPLAY_MODES[mode]
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{alpha_mode}_e{epochs}_s0_", dir=runs))
    print(f"Writing the replay to {run_dir}", flush=True)
    subprocess.run(
        [
            sys.executable, str(ROOT / "src" / "stage3_simplified_attention.py"),
            "--output-dir", str(run_dir), "--device", "cuda", "--seed", "0",
            "--alpha-mode", alpha_mode, "--alpha-log-scale-init", "-5",
            "--train-length", "10", "--epochs", str(epochs), "--batch-size", "64",
            "--train-examples", "2000", "--val-examples", "500", "--d-head", "2",
            "--learning-rate", "0.003", "--weight-decay", "0",
            "--target-position-mode", "fixed_start", "--target-token-count", "1",
            "--non-target-token-count", "1", "--non-target-sampling", "uniform",
            "--eval-lengths", "10", "100", "1000", "10000", "100000", "1000000", "10000000",
            "--test-examples", "50", "--eval-sampling-mode", "random",
            "--eval-batch-size", "16", "--eval-chunk-examples", "50",
        ],
        env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        check=True,
    )
    check_result(run_dir, mode)


if __name__ == "__main__":
    main()
