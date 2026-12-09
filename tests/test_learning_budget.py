import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.evaluate_learning_budget import compare, select_budget
from test_simulator import INSTANCE


class BudgetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def write_run(self, scores, count=6000):
        with (self.folder / "training.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("episode", "validation_mean_cost"))
            writer.writeheader()
            for episode in range(1, count + 1):
                cost = scores.get(episode, 100) if episode % 200 == 0 else ""
                writer.writerow({"episode": episode, "validation_mean_cost": cost})
                if cost != "":
                    (self.folder / f"episode_{episode:04d}.pt").write_bytes(b"checkpoint")

    def test_budget_excludes_later_better_scores_and_breaks_ties_early(self):
        self.write_run({400: 10, 1000: 10, 1400: 5, 4000: 1})
        self.assertEqual(select_budget(self.folder, 1200)[1:], (400, 10))
        self.assertEqual(select_budget(self.folder, 3600)[1:], (1400, 5))
        self.assertEqual(select_budget(self.folder, 6000)[1:], (4000, 1))

    def test_incomplete_training_and_missing_checkpoints_fail(self):
        self.write_run({}, count=1000)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            select_budget(self.folder, 1200)
        (self.folder / "episode_0200.pt").unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint missing"):
            select_budget(self.folder, 1000)

    def test_nonfinite_score_fails(self):
        self.write_run({200: "nan"}, count=1200)
        with self.assertRaisesRegex(ValueError, "invalid validation"):
            select_budget(self.folder, 1200)

    def test_validation_comparison_does_not_load_official_data(self):
        settings = {"mode": "current", "seed": 42, "device": "cuda:0", "hyperparameters": {}}
        experiment = {
            "config": {"seeds": [42, 43], "budgets": [1200, 3600, 6000], "validation_interval": 200},
            "dataset_digests": {"validation": "fingerprint"},
            "hyperparameters": {}, "hardware": {"device": "cuda:0"},
            "atcs": {"k1": 8, "k2": 0.5},
        }
        (self.folder / "experiment.json").write_text(json.dumps(experiment), encoding="utf-8")
        for seed, costs in ((42, (10, 5, 4)), (43, (12, 8, 8))):
            folder = self.folder / f"seed_{seed}"
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps({**settings, "seed": seed}), encoding="utf-8")
            original = self.folder
            self.folder = folder
            self.write_run(dict(zip((400, 1400, 4000), costs)))
            self.folder = original
            for episode, cost in zip((400, 1400, 4000), costs):
                with (folder / f"validation_{episode:04d}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=("instance_id", "total_weighted_tardiness"))
                    writer.writeheader()
                    writer.writerow({"instance_id": 1, "total_weighted_tardiness": cost})
        with patch("scripts.evaluate_learning_budget.load_split", return_value=[INSTANCE]) as load, \
                patch("scripts.evaluate_learning_budget.split_digest", return_value="fingerprint"):
            summary = compare(self.folder)
        load.assert_called_once_with("validation")
        self.assertEqual([row["mean_cost"] for row in summary], [11, 6.5, 6])
        self.assertEqual(summary[0]["seed_population_std"], 1)
        self.assertAlmostEqual(summary[2]["reduction_pct_vs_1200"], 100 * 5 / 11)
        self.assertTrue((self.folder / "comparison" / "validation" / "budget_summary.csv").is_file())
