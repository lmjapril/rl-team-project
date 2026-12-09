"""Compare validation-selected 8- and 28-feature Current DQN policies."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, result_row, rollout, write_json
from scripts.evaluate_learning_budget import select_budget
from scripts.evaluate_static import write_csv
from scripts.run_current_6000 import split_digest
from src.dispatch_rules import atcs
from src.scheduling_env import observation_size
from src.simulator import evaluate_sequence
from src.static_rules import static_sequence


def selected_runs(run, experiment, seeds=None):
    """Validate each source and select within the fixed budget using validation only."""
    config = experiment["config"]
    seeds = config["seeds"] if seeds is None else seeds
    if not set(seeds) <= set(config["seeds"]):
        raise ValueError("Seed not in the experiment configuration")
    expected = {(variant, seed) for variant in config["variants"] for seed in seeds}
    found, selected = set(), []
    for entry in experiment["runs"]:
        variant, seed = entry["variant"], entry["seed"]
        if seed not in seeds:
            continue
        if (variant, seed) not in expected or (variant, seed) in found:
            raise ValueError("Missing, duplicate or unexpected observation experiment runs")
        found.add((variant, seed))
        folder = Path(entry["path"])
        if not folder.is_absolute():
            folder = run / folder
        metadata = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        observation = entry.get("observation", variant)
        algorithm = entry.get("algorithm", "dqn")
        hyperparameters = entry.get("hyperparameters", experiment["hyperparameters"])
        required = {"mode": "current", "seed": seed, "hyperparameters": hyperparameters,
                    "K": experiment["K"], "validation_interval": config["validation_interval"],
                    "validation_epsilon": 0.0, "device": experiment["hardware"]["device"],
                    "torch_version": experiment["hardware"]["torch_version"]}
        if (any(metadata.get(key) != value for key, value in required.items())
                or metadata.get("observation", "summary") != observation
                or metadata.get("observation_size", 8) != observation_size(observation)
                or algorithm not in ("dqn", "double_dqn") or metadata.get("algorithm", "dqn") != algorithm
                or metadata["requested_episodes"] < config["episodes"]):
            raise ValueError(f"{folder}: observation experiment settings differ")
        path, episode, cost = select_budget(folder, config["episodes"], config["validation_interval"])
        digest = sha256(path.read_bytes()).hexdigest()
        if entry["reused"] and (digest != entry["checkpoint_sha256"] or path.name != entry["checkpoint"]
                                or episode != entry["selected_episode"] or cost != entry["validation_mean_cost"]):
            raise ValueError(f"{folder}: frozen baseline selection changed")
        selected.append({
            "variant": variant, "seed": seed, "observation": observation,
            "observation_size": observation_size(observation), "algorithm": algorithm, "hyperparameters": hyperparameters,
            "budget": config["episodes"], "selected_episode": episode, "validation_mean_cost": cost,
            "checkpoint_path": str(path.resolve()), "checkpoint_sha256": digest,
            "reused": entry["reused"], "K": metadata["K"],
        })
    if found != expected:
        raise ValueError("Not all observation variants and seeds are present")
    return selected


def validation_rows(selection, instances):
    path = Path(selection["checkpoint_path"]).parent / f"validation_{selection['selected_episode']:04d}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {item.instance_id: item for item in instances}
    if len(rows) != len(by_id) or {int(row["instance_id"]) for row in rows} != set(by_id):
        raise ValueError(f"{path}: validation coverage differs")
    metrics = ("total_weighted_tardiness", "total_setup_time", "makespan", "tardy_job_count")
    for row in rows:
        item = by_id[int(row["instance_id"])]
        if (int(row["seed"]) != selection["seed"] or row["mode"] != "current"
                or tuple(row[key] for key in ("tau", "r", "eta")) != tuple(str(getattr(item, key)) for key in ("tau", "r", "eta"))):
            raise ValueError(f"{path}: instance or seed metadata differs")
        result = evaluate_sequence(item, tuple(map(int, row["job_sequence"].split())))
        if any(int(row[metric]) != getattr(result, metric) for metric in metrics):
            raise ValueError(f"{path}: saved sequence does not reproduce its metrics")
    if mean(int(row["total_weighted_tardiness"]) for row in rows) != selection["validation_mean_cost"]:
        raise ValueError(f"{path}: mean cost differs from checkpoint selection")
    return rows


def compare(run, split="validation", device="cpu", output=None):
    experiment = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    if experiment.get("experiment_type") not in ("observation_ablation", "training_ablation"):
        raise ValueError("Expected an observation or training ablation experiment")
    for name in {"validation", split}:
        if split_digest(name) != experiment["dataset_digests"][name]:
            raise ValueError(f"{name} data differs from the frozen experiment")
    selections = selected_runs(run, experiment)
    instances = load_split(split)
    config = experiment["config"]
    baseline_variant, target_variant = config["variants"]
    details, costs = [], {variant: {} for variant in config["variants"]}
    for selection in selections:
        variant, seed = selection["variant"], selection["seed"]
        if split == "validation":
            rows = validation_rows(selection, instances)
        else:
            import torch
            from src.dqn import checkpoint_algorithm, checkpoint_observation, greedy_action, load_checkpoint

            torch.set_num_threads(1)
            model, metadata = load_checkpoint(selection["checkpoint_path"], device)
            if (checkpoint_observation(metadata) != selection["observation"] or metadata["seed"] != seed
                    or metadata["episodes"] != selection["selected_episode"]
                    or checkpoint_algorithm(metadata) != selection["algorithm"]
                    or metadata["hyperparameters"] != selection["hyperparameters"]):
                raise ValueError("Checkpoint metadata differs from frozen selection")
            rows = [result_row(item, "current", "dqn", seed, 1,
                    rollout(item, "current", selection["K"], lambda state: greedy_action(model, state),
                            observation=selection["observation"])[1]) for item in instances]
        costs[variant][seed] = {int(row["instance_id"]): int(row["total_weighted_tardiness"]) for row in rows}
        details.extend({"variant": variant, "selected_episode": selection["selected_episode"], **row} for row in rows)
    atcs_settings = experiment["atcs"]
    baseline_costs = {
        "static_current": mean(evaluate_sequence(item, static_sequence(item, "Static Current", 2)).total_weighted_tardiness
                               for item in instances),
        "atcs": mean(evaluate_sequence(item, atcs(item, atcs_settings["k1"], atcs_settings["k2"])).total_weighted_tardiness
                     for item in instances),
    }
    means = []
    for variant in config["variants"]:
        seed_means = [mean(costs[variant][seed].values()) for seed in config["seeds"]]
        settings = next(row for row in selections if row["variant"] == variant)
        means.append({"variant": variant, "observation_size": settings["observation_size"],
                      "algorithm": settings["algorithm"], "learning_rate": settings["hyperparameters"].get("learning_rate"),
                      "split": split, "instance_count": len(instances), "seed_count": len(seed_means),
                      "mean_cost": mean(seed_means), "seed_population_std": pstdev(seed_means)})
    per_seed, paired, averaged = [], [], []
    for seed in config["seeds"]:
        left, right = costs[target_variant][seed], costs[baseline_variant][seed]
        deltas = [left[item.instance_id] - right[item.instance_id] for item in instances]
        per_seed.append({"seed": seed, f"{baseline_variant}_mean_cost": mean(right.values()),
                         f"{target_variant}_mean_cost": mean(left.values()), "mean_cost_difference": mean(deltas),
                         "wins": sum(value < 0 for value in deltas), "ties": deltas.count(0),
                         "losses": sum(value > 0 for value in deltas)})
        paired.extend({"seed": seed, "instance_id": item.instance_id, f"{baseline_variant}_cost": right[item.instance_id],
                       f"{target_variant}_cost": left[item.instance_id], "cost_difference": left[item.instance_id] - right[item.instance_id]}
                      for item in instances)
    for item in instances:
        a = mean(costs[baseline_variant][seed][item.instance_id] for seed in config["seeds"])
        b = mean(costs[target_variant][seed][item.instance_id] for seed in config["seeds"])
        averaged.append({"instance_id": item.instance_id, f"{baseline_variant}_mean_cost": a,
                         f"{target_variant}_mean_cost": b, "cost_difference": b - a})
    a, b = (next(row["mean_cost"] for row in means if row["variant"] == name) for name in (baseline_variant, target_variant))
    output = output or run / "comparison" / split
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "means.csv", means)
    write_csv(output / "per_seed.csv", per_seed)
    write_csv(output / "paired_instances.csv", paired)
    write_csv(output / "paired_averaged.csv", averaged)
    write_csv(output / "evaluation_details.csv", details)
    write_json(output / "selection.json", {"selection_split": "validation", "evaluation_split": split,
                                          "checkpoints": selections})
    summary = {"selection_split": "validation", "evaluation_split": split, "means": means,
               "baseline_costs": baseline_costs, f"{target_variant}_minus_{baseline_variant}": b - a,
               "target_minus_baseline": b - a, "baseline_variant": baseline_variant, "target_variant": target_variant,
               "reduction_pct": 100 * (a - b) / a if a else None,
               "note": "Negative difference and positive reduction indicate improvement. Pair instances after averaging seeds."}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Compare validation-selected observation or training variants.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "raw"), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        compare(args.run.resolve(), args.split, args.device, args.output)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot compare observations: {error}\n")


if __name__ == "__main__":
    main()
