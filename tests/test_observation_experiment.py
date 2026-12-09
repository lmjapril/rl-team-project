import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.dqn_common import result_row
from scripts.evaluate_observation import compare, selected_runs, validation_rows
from scripts.evaluate_static import write_csv
from src.simulator import evaluate_sequence
from test_simulator import INSTANCE


class ObservationExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.experiment = {
            "experiment_type": "observation_ablation",
            "config": {"episodes": 200, "variants": ["summary", "recommended"],
                       "seeds": [42], "validation_interval": 200},
            "hardware": {"device": "cuda:0", "torch_version": "test-version"},
            "hyperparameters": {}, "K": 10,
            "dataset_digests": {"validation": "fingerprint", "raw": "unused"},
            "atcs": {"k1": 8, "k2": .5}, "runs": [],
        }
        for variant, sequence in (("summary", (0, 1)), ("recommended", (1, 0))):
            folder = self.root / variant
            folder.mkdir()
            result = evaluate_sequence(INSTANCE, sequence)
            metadata = {"mode": "current", "seed": 42, "hyperparameters": {}, "K": 10,
                        "device": "cuda:0", "torch_version": "test-version", "requested_episodes": 400,
                        "validation_interval": 200, "validation_epsilon": 0.0}
            if variant == "recommended":
                metadata.update(observation="recommended", observation_size=28)
            (folder / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
            with (folder / "training.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("episode", "validation_mean_cost"))
                writer.writeheader()
                for episode in range(1, 401):
                    cost = result.total_weighted_tardiness if episode == 200 else 0 if episode == 400 else ""
                    writer.writerow({"episode": episode, "validation_mean_cost": cost})
            checkpoint = folder / "episode_0200.pt"
            checkpoint.write_bytes(variant.encode())
            (folder / "episode_0400.pt").write_bytes(b"later-better-but-outside-budget")
            write_csv(folder / "validation_0200.csv", [result_row(INSTANCE, "current", "dqn", 42, 1, result)])
            self.experiment["runs"].append({
                "variant": variant, "seed": 42, "path": str(folder), "budget": 200,
                "reused": variant == "summary", "checkpoint": checkpoint.name,
                "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                "selected_episode": 200, "validation_mean_cost": result.total_weighted_tardiness,
            })
        self.save()

    def save(self):
        (self.root / "experiment.json").write_text(json.dumps(self.experiment), encoding="utf-8")

    def test_comparison_uses_validation_only_and_preserves_difference_sign(self):
        with patch("scripts.evaluate_observation.load_split", return_value=[INSTANCE]) as load, \
                patch("scripts.evaluate_observation.split_digest", return_value="fingerprint"):
            summary = compare(self.root)
        load.assert_called_once_with("validation")
        self.assertEqual([row["mean_cost"] for row in summary["means"]], [20, 31])
        self.assertEqual(summary["recommended_minus_summary"], 11)
        self.assertAlmostEqual(summary["reduction_pct"], -55)
        selection = json.loads((self.root / "comparison/validation/selection.json").read_text())
        self.assertEqual([row["selected_episode"] for row in selection["checkpoints"]], [200, 200])

    def test_changed_baseline_hash_is_rejected(self):
        (self.root / "summary/episode_0200.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "frozen baseline"):
            selected_runs(self.root, self.experiment)

    def test_mismatched_observation_schema_is_rejected(self):
        path = self.root / "recommended/config.json"
        metadata = json.loads(path.read_text())
        metadata["observation_size"] = 8
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "settings differ"):
            selected_runs(self.root, self.experiment)

    def test_validation_sequences_must_reproduce_saved_metrics(self):
        selection = selected_runs(self.root, self.experiment)[0]
        path = self.root / "summary/validation_0200.csv"
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["makespan"] = str(int(rows[0]["makespan"]) + 1)
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "reproduce its metrics"):
            validation_rows(selection, [INSTANCE])

    def test_case_export_can_select_one_completed_seed(self):
        self.experiment["config"]["seeds"] = [42, 43]
        self.assertEqual(len(selected_runs(self.root, self.experiment, seeds=[42])), 2)
        with self.assertRaisesRegex(ValueError, "Not all"):
            selected_runs(self.root, self.experiment)
