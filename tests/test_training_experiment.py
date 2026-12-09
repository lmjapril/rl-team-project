import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_observation_experiment as fixtures
from test_dqn import TORCH_ERROR
from scripts.evaluate_observation import compare, selected_runs
from scripts.run_training_experiment import settings

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(TORCH_ERROR, "PyTorch unavailable")
class TrainingConfigurationTests(unittest.TestCase):
    def test_the_two_experiments_change_independent_settings(self):
        for name, changed in (("current_low_lr_3600.json", {"learning_rate"}),
                              ("current_double_dqn_3600.json", set())):
            config = json.loads((ROOT / "configs" / name).read_text())
            base, target = settings(config)
            self.assertEqual({key for key in base if base[key] != target[key]}, changed)
            if changed:
                self.assertEqual(config["target_algorithm"], "dqn")
                self.assertEqual(target["learning_rate"], .0003)
            else:
                self.assertEqual(config["target_algorithm"], "double_dqn")
                self.assertEqual(target["learning_rate"], .001)

    def test_double_experiment_cannot_also_lower_the_learning_rate(self):
        config = json.loads((ROOT / "configs/current_double_dqn_3600.json").read_text())
        config["target_learning_rate"] = .0003
        with self.assertRaisesRegex(ValueError, "original learning rate"):
            settings(config)


class TrainingComparisonTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ObservationExperimentTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.experiment = self.fixture.experiment
        self.experiment["experiment_type"] = "training_ablation"
        self.experiment["config"]["variants"] = ["baseline", "low_lr"]
        self.experiment["hyperparameters"] = {"learning_rate": .001}
        for entry, variant, rate in zip(self.experiment["runs"], ("baseline", "low_lr"), (.001, .0003)):
            entry.update(variant=variant, observation="recommended", algorithm="dqn",
                         hyperparameters={"learning_rate": rate})
            path = Path(entry["path"]) / "config.json"
            metadata = json.loads(path.read_text())
            metadata.update(observation="recommended", observation_size=28,
                            hyperparameters={"learning_rate": rate})
            path.write_text(json.dumps(metadata))
        self.fixture.save()

    def test_different_learning_rates_compare_with_the_same_observations(self):
        with patch("scripts.evaluate_observation.load_split", return_value=[fixtures.INSTANCE]), \
                patch("scripts.evaluate_observation.split_digest", return_value="fingerprint"):
            result = compare(self.root)
        self.assertEqual([row["observation_size"] for row in result["means"]], [28, 28])
        self.assertEqual([row["learning_rate"] for row in result["means"]], [.001, .0003])
        self.assertEqual(result["target_minus_baseline"], 11)
        self.assertEqual(result["target_variant"], "low_lr")

    def test_mislabeled_learning_rate_is_rejected(self):
        self.experiment["runs"][1]["hyperparameters"]["learning_rate"] = .001
        with self.assertRaisesRegex(ValueError, "settings differ"):
            selected_runs(self.root, self.experiment)

    def test_double_algorithm_metadata_is_required(self):
        self.experiment["config"]["variants"] = ["baseline", "double_dqn"]
        entry = self.experiment["runs"][1]
        entry.update(variant="double_dqn", algorithm="double_dqn", hyperparameters={"learning_rate": .001})
        path = Path(entry["path"]) / "config.json"
        metadata = json.loads(path.read_text())
        metadata["hyperparameters"]["learning_rate"] = .001
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            selected_runs(self.root, self.experiment)
        metadata["algorithm"] = "double_dqn"
        path.write_text(json.dumps(metadata))
        rows = selected_runs(self.root, self.experiment)
        self.assertEqual([row["algorithm"] for row in rows], ["dqn", "double_dqn"])
