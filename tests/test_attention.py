"""Check the binary task, attention equations and a small CPU training run."""

import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from src.data import make_two_token_dataset
from src.evaluation import target_attention_theory
from src.model import SimplifiedLastQueryAttentionClassifier


ROOT = Path(__file__).resolve().parents[1]


class AttentionTests(unittest.TestCase):
    def test_balanced_detection_data(self):
        tokens, labels, *_ = make_two_token_dataset(
            length=10, examples=32, seed=7, target_position_mode="fixed_start",
            target_token_count=1, non_target_token_count=1, non_target_sampling="uniform",
        )
        self.assertEqual(tuple(tokens.shape), (32, 10))
        self.assertEqual(labels.sum().item(), 16)
        self.assertTrue(torch.equal((tokens == 0).sum(dim=1), labels))
        self.assertTrue(torch.equal(tokens[:, 0] == 0, labels))
        self.assertTrue((tokens[:, 1:] == 1).all())

    def test_scaling_and_target_mass(self):
        # A unit query and keys 1 and 0 give a known score margin of one.
        for mode in ("constant", "log", "learned_log"):
            model = SimplifiedLastQueryAttentionClassifier(
                d_head=1, alpha_mode=mode, alpha_log_scale_init=0.0,
            )
            with torch.no_grad():
                model.query_projection.weight.copy_(torch.tensor([[0., 1.]]))
                model.key_projection.weight.copy_(torch.tensor([[1., 0.]]))
            for n in (10, 100):
                with self.subTest(mode=mode, length=n):
                    scale = {
                        "constant": 1.0,
                        "log": math.log(n),
                        "learned_log": 1 + math.log(2) * math.log1p(n),
                    }[mode]
                    tokens = torch.ones((2, n), dtype=torch.long)
                    tokens[0, 0] = 0
                    _, details = model(tokens, return_details=True)
                    self.assertAlmostEqual(details["alpha"][0].item(), scale, places=5)
                    expected = 1 / (1 + (n - 1) * math.exp(-scale))
                    theory = target_attention_theory(
                        length=n, alpha=details["alpha"][0], delta=torch.tensor(1.0),
                    )
                    self.assertAlmostEqual(theory.item(), expected, places=6)
                    mass = details["attention_output"][:, 0]
                    self.assertAlmostEqual(mass[0].item(), expected, places=6)
                    self.assertEqual(mass[1].item(), 0.0)

    def test_cpu_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([
                sys.executable, "src/train.py", "--smoke-test", "--device", "cpu",
                "--alpha-mode", "learned_log", "--output-dir", folder,
            ], cwd=ROOT, check=True)
            run = Path(folder)
            checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["optimizer_updates"], 8)
            weights = checkpoint["state_dict"]
            self.assertTrue(all(torch.isfinite(w).all() for w in weights.values()))
            self.assertNotEqual(weights["alpha_log_scale_unconstrained"].item(),
                                checkpoint["alpha_log_scale_init"])
            with (run / "metrics_by_length.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(row["length"]) for row in rows], [10, 20])
            for row in rows:
                self.assertTrue(0 < float(row["mean_empirical_target_attention"]) < 1)
                self.assertTrue(math.isfinite(float(row["mean_logit_positive"])))
