"""Freeze validation choices and evaluate all four additional experiments on official WTSDS data."""

import argparse
from collections import defaultdict
import csv
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pstdev
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, result_row, rollout, write_json
from scripts.evaluate_learning_budget import select_budget
from scripts.evaluate_observation import selected_runs, validation_rows
from scripts.evaluate_static import write_csv
from scripts.run_current_6000 import configure_gpu, split_digest
from src.dispatch_rules import atcs
from src.simulator import evaluate_sequence
from src.static_rules import static_sequence

SEEDS = (42, 43, 44)
BUDGETS = (1200, 3600, 6000)
MAIN_BUDGET = 3600
SOURCES = {
    "budget": "current_6000_gpu4",
    "observation": "current_observation_3600_gpu4",
    "learning_rate": "current_low_lr_3600_gpu4",
    "double_dqn": "current_double_dqn_3600_gpu4",
}
LABELS = {
    "summary": "DQN 8 features\nlr=0.001",
    "recommended": "DQN 28 features\nlr=0.001",
    "low_lr": "DQN 28 features\nlr=0.0003",
    "double_dqn": "Double DQN 28 features\nlr=0.001",
    "static_current": "Static Current",
    "atcs": "ATCS",
}
EFFECTS = (("observation", "summary", "recommended"),
           ("learning_rate", "recommended", "low_lr"),
           ("double_dqn", "recommended", "double_dqn"))
COST = "total_weighted_tardiness"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint_entry(selection):
    """Read weights and metadata without evaluating any official instance."""
    from src.dqn import checkpoint_algorithm, checkpoint_observation, load_checkpoint

    path = Path(selection["checkpoint_path"]).resolve()
    digest = sha256(path.read_bytes()).hexdigest()
    require(digest == selection["checkpoint_sha256"], f"{path}: checkpoint hash changed")
    _, metadata = load_checkpoint(path)
    expected = {"mode": "current", "seed": selection["seed"], "episodes": selection["selected_episode"],
                "K": selection["K"], "hyperparameters": selection["hyperparameters"],
                "validation_mean_cost": selection["validation_mean_cost"]}
    require(all(metadata.get(key) == value for key, value in expected.items())
            and checkpoint_observation(metadata) == selection["observation"]
            and checkpoint_algorithm(metadata) == selection["algorithm"], f"{path}: checkpoint metadata differs")
    return {"path": str(path), "sha256": digest, **expected,
            "observation": selection["observation"], "algorithm": selection["algorithm"],
            "torch_version": metadata["torch_version"]}


def saved_selections(run, experiment, validation):
    selections = selected_runs(run, experiment)
    saved = json.loads((run / "comparison/validation/selection.json").read_text(encoding="utf-8"))
    require(saved.get("selection_split") == saved.get("evaluation_split") == "validation",
            f"{run}: expected the existing validation selection")
    frozen = {(row["variant"], row["seed"]): row for row in saved["checkpoints"]}
    require(set(frozen) == {(row["variant"], row["seed"]) for row in selections},
            f"{run}: validation selection coverage differs")
    for row in selections:
        original = frozen[row["variant"], row["seed"]]
        require(all(row[key] == original[key] for key in
                    ("checkpoint_sha256", "selected_episode", "validation_mean_cost", "observation_size"))
                and row["observation"] == original.get("observation", {8: "summary", 28: "recommended"}.get(original.get("observation_size")))
                and row["algorithm"] == original.get("algorithm", "dqn"),
                f"{run}: previously reported validation selection changed")
        validation_rows(row, validation)
    return selections


def build_plan(source_root):
    """Choose checkpoints using saved validation records only, before official inference."""
    folders = {name: source_root / folder for name, folder in SOURCES.items()}
    experiments = {name: json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
                   for name, folder in folders.items()}
    seen = set()
    datasets = {split: load_split(split, seen) for split in ("train", "validation", "raw")}
    digests = {split: split_digest(split) for split in datasets}
    original = experiments["observation"]
    for name, experiment in experiments.items():
        require(experiment["dataset_digests"] == digests, f"{name}: data fingerprint differs")
        require(experiment["config"]["seeds"] == list(SEEDS)
                and experiment["config"]["mode"] == "current", f"{name}: seeds or mode differ")
        require(experiment["atcs"] == original["atcs"], f"{name}: frozen ATCS settings differ")
        require(experiment["hyperparameters"] == original["hyperparameters"], f"{name}: baseline settings differ")
        require(experiment["hardware"] == original["hardware"], f"{name}: training hardware differs")
    require(experiments["budget"]["config"]["budgets"] == list(BUDGETS), "Learning budgets differ")
    for name in ("observation", "learning_rate", "double_dqn"):
        require(experiments[name]["config"]["episodes"] == MAIN_BUDGET, f"{name}: comparison budget differs")
    selections = {name: saved_selections(folders[name], experiments[name], datasets["validation"])
                  for name in ("observation", "learning_rate", "double_dqn")}
    main = {(row["variant"], row["seed"]): row for row in selections["observation"]}
    require(set(main) == {(variant, seed) for variant in ("summary", "recommended") for seed in SEEDS},
            "Observation experiment coverage differs")
    for name, target in (("learning_rate", "low_lr"), ("double_dqn", "double_dqn")):
        rows = selections[name]
        require({(row["variant"], row["seed"]) for row in rows}
                == {(variant, seed) for variant in ("baseline", target) for seed in SEEDS},
                f"{name}: comparison coverage differs")
        for row in rows:
            if row["variant"] == "baseline":
                require(row["checkpoint_sha256"] == main["recommended", row["seed"]]["checkpoint_sha256"],
                        f"{name}: baseline is not the shared 28-feature DQN")
            else:
                main[row["variant"], row["seed"]] = row
    base = original["hyperparameters"]
    evaluations, by_hash = [], {}

    def register(selection):
        entry = checkpoint_entry(selection)
        require(entry["K"] == original["K"], "Reward scale differs")
        digest = entry["sha256"]
        if digest not in by_hash:
            entry["id"] = f"model_{len(evaluations) + 1:02d}"
            by_hash[digest] = entry["id"]
            evaluations.append(entry)
        return by_hash[digest]

    comparisons = []
    for variant in ("summary", "recommended", "low_lr", "double_dqn"):
        for seed in SEEDS:
            row = main[variant, seed]
            expected = {**base, "learning_rate": .0003 if variant == "low_lr" else .001}
            require(row["hyperparameters"] == expected
                    and row["observation"] == ("summary" if variant == "summary" else "recommended")
                    and row["algorithm"] == ("double_dqn" if variant == "double_dqn" else "dqn"),
                    f"{variant}/{seed}: settings differ from the intended independent ablation")
            comparisons.append({"variant": variant, "seed": seed, "checkpoint_id": register(row)})
    budgets = []
    experiment = experiments["budget"]
    for seed in SEEDS:
        folder = folders["budget"] / f"seed_{seed}"
        metadata = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        require(metadata["seed"] == seed and metadata["mode"] == "current"
                and metadata["hyperparameters"] == base and metadata["K"] == original["K"]
                and metadata["device"] == experiment["hardware"]["device"], f"{folder}: settings differ")
        for budget in BUDGETS:
            path, episode, selected_cost = select_budget(folder, budget, experiment["config"]["validation_interval"])
            for selection, path, episode in (("best", path, episode),
                                             ("endpoint", folder / f"episode_{budget:04d}.pt", budget)):
                with (folder / f"validation_{episode:04d}.csv").open(newline="", encoding="utf-8") as stream:
                    cost = mean(int(row[COST]) for row in csv.DictReader(stream))
                if selection == "best":
                    require(cost == selected_cost, f"{folder}: validation CSV and training log disagree")
                row = {"seed": seed, "selected_episode": episode, "validation_mean_cost": cost,
                       "checkpoint_path": str(path), "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
                       "observation": "summary", "algorithm": "dqn", "hyperparameters": base, "K": metadata["K"]}
                validation_rows(row, datasets["validation"])
                if selection == "best" and budget == MAIN_BUDGET:
                    require(row["checkpoint_sha256"] == main["summary", seed]["checkpoint_sha256"],
                            "Learning-budget experiment and observation baseline disagree")
                budgets.append({"budget": budget, "selection": selection, "seed": seed,
                                "checkpoint_id": register(row)})
    plan = {"selection_split": "validation", "evaluation_split": "raw", "seeds": list(SEEDS),
            "dataset_digests": digests, "instance_counts": {name: len(items) for name, items in datasets.items()},
            "sources": {name: str(folder.resolve()) for name, folder in folders.items()},
            "training_hardware": original["hardware"], "atcs": original["atcs"],
            "static_current_weight_id": 2, "labels": LABELS, "evaluations": evaluations,
            "comparisons": comparisons, "learning_budgets": budgets,
            "note": "All model choices use validation only. Endpoints are fixed by episode, not test cost. "
                    "Repeated checkpoints are evaluated once. No training or ATCS tuning is performed."}
    return plan, datasets["raw"]


def verify_checkpoint(entry, device):
    from src.dqn import checkpoint_algorithm, checkpoint_observation, load_checkpoint

    path = Path(entry["path"])
    require(sha256(path.read_bytes()).hexdigest() == entry["sha256"], f"{path}: checkpoint changed after freezing")
    model, metadata = load_checkpoint(path, device)
    require(all(metadata.get(key) == entry[key] for key in
                ("mode", "seed", "episodes", "K", "hyperparameters", "validation_mean_cost", "torch_version"))
            and checkpoint_observation(metadata) == entry["observation"]
            and checkpoint_algorithm(metadata) == entry["algorithm"], f"{path}: frozen metadata differs")
    return model


def reduction(reference, target):
    return 100 * (reference - target) / reference if reference else None


def summarize(plan, costs):
    """Keep seed averages and paired instances separate; deterministic rules have no seed std."""
    groups = defaultdict(list)
    entries = {row["id"]: row for row in plan["evaluations"]}
    per_seed = []
    for row in plan["comparisons"]:
        key = row["checkpoint_id"]
        seed_mean = mean(costs[key].values())
        groups[row["variant"]].append(key)
        per_seed.append({"variant": row["variant"], "seed": row["seed"],
                         "selected_episode": entries[key]["episodes"], "checkpoint_id": key,
                         "validation_mean_cost": entries[key]["validation_mean_cost"], "mean_cost": seed_mean})
    means = [{"variant": name, "instance_count": len(costs[keys[0]]), "seed_count": len(keys),
              "mean_cost": mean(mean(costs[key].values()) for key in keys),
              "seed_population_std": pstdev(mean(costs[key].values()) for key in keys)}
             for name, keys in groups.items()]
    for name in ("static_current", "atcs"):
        means.append({"variant": name, "instance_count": len(costs[name]), "seed_count": 0,
                      "mean_cost": mean(costs[name].values()), "seed_population_std": None})
    effects, paired = [], []
    for name, baseline, target in EFFECTS:
        ids = sorted(costs[groups[baseline][0]])
        delta = []
        for instance_id in ids:
            left = mean(costs[key][instance_id] for key in groups[baseline])
            right = mean(costs[key][instance_id] for key in groups[target])
            delta.append(right - left)
            paired.append({"experiment": name, "instance_id": instance_id,
                           "baseline_cost": left, "target_cost": right, "cost_difference": right - left})
        left = mean(row["mean_cost"] for row in per_seed if row["variant"] == baseline)
        right = mean(row["mean_cost"] for row in per_seed if row["variant"] == target)
        val_left = mean(row["validation_mean_cost"] for row in per_seed if row["variant"] == baseline)
        val_right = mean(row["validation_mean_cost"] for row in per_seed if row["variant"] == target)
        effects.append({"experiment": name, "baseline": baseline, "target": target,
                        "validation_reduction_pct": reduction(val_left, val_right),
                        "official_reduction_pct": reduction(left, right),
                        "official_cost_difference": right - left,
                        "wins": sum(x < 0 for x in delta), "ties": delta.count(0), "losses": sum(x > 0 for x in delta)})
    budgets = []
    for budget in sorted({row["budget"] for row in plan["learning_budgets"]}):
        for selection in ("endpoint", "best"):
            keys = [row["checkpoint_id"] for row in plan["learning_budgets"]
                    if row["budget"] == budget and row["selection"] == selection]
            values = [mean(costs[key].values()) for key in keys]
            budgets.append({"budget": budget, "selection": selection, "mean_cost": mean(values),
                            "seed_population_std": pstdev(values), "seed_count": len(keys),
                            "validation_mean_cost": mean(entries[key]["validation_mean_cost"] for key in keys)})
    summary = {"selection_split": "validation", "evaluation_split": "raw",
               "instance_count": len(costs["atcs"]), "seeds": plan["seeds"], "means": means,
               "effects": effects, "learning_budgets": budgets,
               "note": "Lower cost is better. Positive reduction is improvement. Seed std is population std. "
                       "Paired wins/losses compare costs after averaging the three training seeds."}
    return summary, per_seed, paired


def evaluate(plan, instances, device, output):
    from src.dqn import greedy_action

    require(split_digest("raw") == plan["dataset_digests"]["raw"], "Official dataset changed after freezing")
    expected_ids = {item.instance_id for item in instances}
    costs, details = {}, []
    rules = {"static_current": lambda item: static_sequence(item, "Static Current", plan["static_current_weight_id"]),
             "atcs": lambda item: atcs(item, plan["atcs"]["k1"], plan["atcs"]["k2"])}
    for name, generate in rules.items():
        rows = [result_row(item, "current", name, "", 1, evaluate_sequence(item, generate(item))) for item in instances]
        costs[name] = {row["instance_id"]: row[COST] for row in rows}
        details.extend({"checkpoint_id": name, **row} for row in rows)
    for index, entry in enumerate(plan["evaluations"], 1):
        model = verify_checkpoint(entry, device)
        choose = partial(greedy_action, model)
        rows = [result_row(item, "current", entry["algorithm"], entry["seed"], 1,
                           rollout(item, "current", entry["K"], choose, observation=entry["observation"])[1])
                for item in instances]
        costs[entry["id"]] = {row["instance_id"]: row[COST] for row in rows}
        require(set(costs[entry["id"]]) == expected_ids, "Official coverage differs")
        write_csv(output / "models" / f"{entry['id']}.csv", rows)
        details.extend({"checkpoint_id": entry["id"], **row} for row in rows)
        print(f"[{index}/{len(plan['evaluations'])}] {entry['observation']} {entry['algorithm']} "
              f"seed={entry['seed']} episode={entry['episodes']} official_cost={mean(costs[entry['id']].values()):.2f}", flush=True)
    summary, per_seed, paired = summarize(plan, costs)
    write_csv(output / "means.csv", summary["means"])
    write_csv(output / "per_seed.csv", per_seed)
    write_csv(output / "experiment_effects.csv", summary["effects"])
    write_csv(output / "learning_budget.csv", summary["learning_budgets"])
    write_csv(output / "paired_instances.csv", paired)
    write_csv(output / "evaluation_details.csv", details)
    conditions = []
    by_id = {item.instance_id: item for item in instances}
    for experiment, _, _ in EFFECTS:
        for field in ("tau", "r", "eta"):
            for value in sorted({getattr(item, field) for item in instances}):
                rows = [row for row in paired if row["experiment"] == experiment
                        and getattr(by_id[row["instance_id"]], field) == value]
                left, right = mean(row["baseline_cost"] for row in rows), mean(row["target_cost"] for row in rows)
                conditions.append({"experiment": experiment, "group": f"{field}/{value}", "instance_count": len(rows),
                                   "baseline_mean_cost": left, "target_mean_cost": right, "reduction_pct": reduction(left, right)})
    write_csv(output / "condition_effects.csv", conditions)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT / "results/dqn")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int, default=4, help="Physical NVIDIA GPU index for inference")
    parser.add_argument("--cpu", action="store_true", help="Run inference on CPU instead")
    parser.add_argument("--plan-only", action="store_true", help="Verify all sources without official inference or output files")
    args = parser.parse_args()
    try:
        output = (args.output or ROOT / "results/dqn" / ("additional_official_cpu" if args.cpu else f"additional_official_gpu{args.gpu}")).resolve()
        require(not output.exists(), f"{output} already exists; choose a new --output")
        plan, instances = build_plan(args.source_root.resolve())
        print(json.dumps({"output": str(output), "instance_counts": plan["instance_counts"],
                          "main_models": len(plan["comparisons"]), "unique_checkpoints": len(plan["evaluations"]),
                          "learning_budgets": sorted({row["budget"] for row in plan["learning_budgets"]}),
                          "checkpoints": [{key: row[key] for key in ("id", "seed", "episodes", "observation", "algorithm")}
                                          for row in plan["evaluations"]]}, indent=2), flush=True)
        if args.plan_only:
            return
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if args.cpu:
            hardware = {"device": "cpu", "torch_version": str(torch.__version__)}
        else:
            hardware = configure_gpu(args.gpu)
            require(hardware["torch_version"] == plan["training_hardware"]["torch_version"], "PyTorch version differs from training")
        plan["evaluation_hardware"] = hardware
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "manifest.json", plan)
        summary = evaluate(plan, instances, hardware["device"], output)
        try:
            from scripts.plot_additional_official import plot

            plot(output, summary, plan)
        except ImportError:
            print("CSV/JSON evaluation complete. Install requirements-report.txt and run plot_additional_official.py for figures.", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Official evaluation finished: {output}", flush=True)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Official evaluation stopped: {error}\n")


if __name__ == "__main__":
    main()
