"""Retrain one Table 1 seed and verify its results against the published data."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import table2
    from .table1 import CONDITIONS, SEED_DATA
else:
    import table2
    from table1 import CONDITIONS, SEED_DATA


ROOT = Path(__file__).resolve().parents[1]
# Map each public mode to its runner name and default epoch count.
REPLAY_MODES = {
    "constant": ("constant", 50),
    "fixed-log": ("log", 50),
    "learned-log": ("learned_log", 200),
}


def check_result(run_dir, mode="learned-log", epochs=None, seed=0):
    alpha_mode, default_epochs = REPLAY_MODES[mode]
    if epochs is None:
        epochs = default_epochs
    with SEED_DATA.open(encoding="utf-8", newline="") as source:
        reference, = (
            row for row in csv.DictReader(source)
            if (row["alpha_mode"], row["epochs"], row["seed"], row["length"])
            == (alpha_mode, str(epochs), str(seed), "10000000")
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
    print(f"Exact match to Table 1: {mode} ({epochs} epochs), seed {seed}, 10,000,000 tokens.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=REPLAY_MODES, default="learned-log",
        help="Attention scaling condition to replay (default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, choices=range(5), default=0,
                        help="Table 1 training seed (default: %(default)s).")
    parser.add_argument("--epochs", type=int, help="Training budget for the selected Table 1 mode.")
    args = parser.parse_args()
    alpha_mode, default_epochs = REPLAY_MODES[args.mode]
    epochs = default_epochs if args.epochs is None else args.epochs
    allowed_epochs = CONDITIONS[alpha_mode][1]
    if epochs not in allowed_epochs:
        choices = ", ".join(map(str, allowed_epochs))
        parser.error(f"--mode {args.mode} supports --epochs {choices}")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{alpha_mode}_e{epochs}_s{args.seed}_", dir=runs))
    print(f"Writing the replay to {run_dir}", flush=True)
    subprocess.run(
        [
            sys.executable, str(ROOT / "src" / "train.py"),
            "--output-dir", str(run_dir), "--device", "cuda", "--seed", str(args.seed),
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
    check_result(run_dir, args.mode, epochs, args.seed)
    if alpha_mode == "learned_log" and epochs in table2.EPOCHS:
        table2.print_table([run_dir])
    if (alpha_mode, epochs, args.seed) == ("learned_log", 200, 1):
        if __package__:
            from .figure2 import reproduce
        else:
            from figure2 import reproduce

        reproduce(run_dir)


if __name__ == "__main__":
    main()
