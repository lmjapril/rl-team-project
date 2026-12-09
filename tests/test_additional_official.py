import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import evaluate_additional_official as suite
from scripts.dqn_common import result_row, rollout, write_json
from scripts.evaluate_observation import selected_runs
from scripts.evaluate_static import write_csv
from src.simulator import evaluate_sequence
from test_dqn import TORCH_ERROR
from test_simulator import INSTANCE


@unittest.skipIf(TORCH_ERROR, "PyTorch unavailable")
class OfficialSuiteTests(unittest.TestCase):
    """Use synthetic two-job data and real tiny checkpoints; never access official schedules."""

    def setUp(self):
        import torch
        from src.dqn import DQNConfig, greedy_action, network

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "output"
        self.base = asdict(DQNConfig(hidden_size=4))
        self.hardware = {"device": "cpu", "torch_version": str(torch.__version__)}
        self.atcs = {"k1": 8, "k2": .5}
        self.digests = dict.fromkeys(("train", "validation", "raw"), "fingerprint")
        folders = {key: self.root / name for key, name in suite.SOURCES.items()}
        self.datasets = {"train": [INSTANCE], "validation": [INSTANCE],
                         "raw": [replace(INSTANCE, due_dates=(0, 0))]}
        for target, value in (("SEEDS", (42,)), ("BUDGETS", (200, 400)), ("MAIN_BUDGET", 200)):
            patcher = patch.object(suite, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(suite, "split_digest", return_value="fingerprint")
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(suite, "load_split", side_effect=lambda split, seen=None: self.datasets[split])
        self.load_split = patcher.start()
        self.addCleanup(patcher.stop)
        common = {"hardware": self.hardware, "hyperparameters": self.base,
                  "dataset_digests": self.digests, "atcs": self.atcs, "K": 10}
        base_config = {"mode": "current", "episodes": 200, "seeds": [42], "validation_interval": 200}
        paths = {"summary": folders["budget"] / "seed_42",
                 "recommended": folders["observation"] / "recommended/seed_42",
                 "low_lr": folders["learning_rate"] / "low_lr/seed_42",
                 "double_dqn": folders["double_dqn"] / "double_dqn/seed_42"}
        validation_costs = {}
        for variant, folder in paths.items():
            folder.mkdir(parents=True)
            observation = "summary" if variant == "summary" else "recommended"
            algorithm = "double_dqn" if variant == "double_dqn" else "dqn"
            hyperparameters = {**self.base, "learning_rate": .0003 if variant == "low_lr" else .001}
            metadata = {"mode": "current", "seed": 42, "K": 10, **self.hardware,
                        "observation": observation, "observation_size": 8 if observation == "summary" else 28,
                        "algorithm": algorithm, "hyperparameters": hyperparameters,
                        "requested_episodes": 400, "validation_interval": 200, "validation_epsilon": 0.0}
            write_json(folder / "config.json", metadata)
            model = network(4, observation=observation)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model[-1].bias[0] = 1
            result = rollout(INSTANCE, "current", 10, lambda state: greedy_action(model, state), observation=observation)[1]
            validation_costs[variant] = result.total_weighted_tardiness
            for episode in (200, 400):
                checkpoint = {**metadata, "episodes": episode, "validation_mean_cost": result.total_weighted_tardiness,
                              "model": model.state_dict()}
                torch.save(checkpoint, folder / f"episode_{episode:04d}.pt")
                write_csv(folder / f"validation_{episode:04d}.csv",
                          [result_row(INSTANCE, "current", "dqn", 42, 1, result)])
            write_csv(folder / "training.csv", [{"episode": episode,
                      "validation_mean_cost": result.total_weighted_tardiness if episode in (200, 400) else ""}
                      for episode in range(1, 401)])
        budget = {**common, "config": {**base_config, "episodes": 400, "budgets": [200, 400]}}
        write_json(folders["budget"] / "experiment.json", budget)

        def entry(variant, source, reused):
            folder = paths[source]
            checkpoint = folder / "episode_0200.pt"
            metadata = json.loads((folder / "config.json").read_text())
            return {"variant": variant, "seed": 42, "path": str(folder), "reused": reused,
                    "observation": metadata["observation"], "algorithm": metadata["algorithm"],
                    "hyperparameters": metadata["hyperparameters"], "checkpoint": checkpoint.name,
                    "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                    "selected_episode": 200, "validation_mean_cost": validation_costs[source], "K": 10}

        experiments = {
            "observation": {**common, "experiment_type": "observation_ablation",
                            "config": {**base_config, "variants": ["summary", "recommended"]},
                            "runs": [entry("summary", "summary", True), entry("recommended", "recommended", False)]},
        }
        for name, target in (("learning_rate", "low_lr"), ("double_dqn", "double_dqn")):
            experiments[name] = {**common, "experiment_type": "training_ablation",
                                 "config": {**base_config, "variants": ["baseline", target]},
                                 "runs": [entry("baseline", "recommended", True), entry(target, target, False)]}
        for name, experiment in experiments.items():
            folder = folders[name]
            write_json(folder / "experiment.json", experiment)
            selections = selected_runs(folder, experiment)
            if name == "observation":
                # Earlier observation reports predate the explicit schema/algorithm fields.
                for selection in selections:
                    del selection["observation"]
                    del selection["algorithm"]
            (folder / "comparison/validation").mkdir(parents=True)
            write_json(folder / "comparison/validation/selection.json", {
                "selection_split": "validation", "evaluation_split": "validation", "checkpoints": selections})
        self.folders = folders

    def test_freezes_all_variants_and_reuses_repeated_budget_checkpoints(self):
        plan, instances = suite.build_plan(self.root)
        self.assertEqual({row["variant"] for row in plan["comparisons"]},
                         {"summary", "recommended", "low_lr", "double_dqn"})
        self.assertEqual(len(plan["evaluations"]), 5)  # Episode 200 is both a main model and an endpoint.
        best = [row["checkpoint_id"] for row in plan["learning_budgets"] if row["selection"] == "best"]
        self.assertEqual(len(set(best)), 1)
        self.assertEqual(instances, self.datasets["raw"])
        self.assertFalse(self.output.exists())

    def test_changed_previously_reported_selection_is_rejected(self):
        path = self.folders["double_dqn"] / "comparison/validation/selection.json"
        saved = json.loads(path.read_text())
        saved["checkpoints"][-1]["checkpoint_sha256"] = "wrong"
        write_json(path, saved)
        with self.assertRaisesRegex(ValueError, "previously reported"):
            suite.build_plan(self.root)

    def test_dataset_change_is_rejected_before_inference(self):
        with patch.object(suite, "split_digest", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                suite.build_plan(self.root)

    def test_checkpoint_mutation_after_freeze_is_rejected(self):
        plan, _ = suite.build_plan(self.root)
        entry = plan["evaluations"][0]
        Path(entry["path"]).write_bytes(b"changed after validation selection")
        with self.assertRaisesRegex(ValueError, "changed after freezing"):
            suite.verify_checkpoint(entry, "cpu")

    def test_synthetic_end_to_end_inference_and_plotting(self):
        from scripts.plot_additional_official import plot

        plan, instances = suite.build_plan(self.root)
        self.output.mkdir()
        write_json(self.output / "manifest.json", plan)
        summary = suite.evaluate(plan, instances, "cpu", self.output)
        plot(self.output, summary, plan)
        self.assertEqual(summary["evaluation_split"], "raw")
        self.assertEqual(len(summary["means"]), 6)
        self.assertEqual(len(summary["effects"]), 3)
        self.assertEqual(len(summary["learning_budgets"]), 4)
        self.assertEqual([row["seed_count"] for row in summary["means"]], [1, 1, 1, 1, 0, 0])
        with (self.output / "evaluation_details.csv").open() as stream:
            details = list(csv.DictReader(stream))
        self.assertEqual(len(details), 7)  # Five unique checkpoints and two deterministic rules.
        for row in details:
            result = evaluate_sequence(instances[0], tuple(map(int, row["job_sequence"].split())))
            self.assertEqual(int(row[suite.COST]), result.total_weighted_tardiness)
        self.assertEqual(len(list((self.output / "figures").glob("*.png"))), 3)
        self.assertNotEqual(summary["means"][0]["mean_cost"], summary["learning_budgets"][0]["validation_mean_cost"])

    def test_effects_average_seeds_before_counting_instance_wins(self):
        plan = {"seeds": [42, 43], "learning_budgets": [], "evaluations": [], "comparisons": []}
        costs = {"atcs": {1: 1, 2: 1}, "static_current": {1: 2, 2: 2}}
        for variant, values in (("summary", ((100, 100), (100, 100))),
                                ("recommended", ((50, 90), (130, 80))),
                                ("low_lr", ((40, 80), (120, 70))),
                                ("double_dqn", ((60, 100), (140, 90)))):
            for seed, pair in zip(plan["seeds"], values):
                key = f"{variant}_{seed}"
                costs[key] = dict(zip((1, 2), pair))
                plan["comparisons"].append({"variant": variant, "seed": seed, "checkpoint_id": key})
                plan["evaluations"].append({"id": key, "episodes": 200, "validation_mean_cost": 100})
        summary, _, _ = suite.summarize(plan, costs)
        observation = summary["effects"][0]
        self.assertEqual(observation["wins"], 2)
        self.assertEqual(observation["losses"], 0)
        self.assertEqual(observation["official_reduction_pct"], 12.5)
        self.assertEqual(summary["effects"][2]["official_cost_difference"], 10)


if __name__ == "__main__":
    unittest.main()
