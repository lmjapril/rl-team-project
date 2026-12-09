"""Compare validation-selected checkpoints at fixed learning budgets; optionally test on official data."""

import argparse
import csv
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, result_row, rollout, write_json
from scripts.evaluate_static import write_csv
from scripts.run_current_6000 import split_digest
from src.dispatch_rules import atcs
from src.simulator import evaluate_sequence
from src.static_rules import static_sequence


def select_budget(folder, budget, interval=200):
    """Select solely on validation within the budget, breaking ties by earlier episode."""
    with (folder / "training.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["episode"]) for row in rows] != list(range(1, len(rows) + 1)) or len(rows) < budget:
        raise ValueError(f"{folder}: incomplete or non-contiguous training for budget {budget}")
    scores = [
        (float(row["validation_mean_cost"]), int(row["episode"]))
        for row in rows[:budget] if row["validation_mean_cost"]
    ]
    if [episode for _, episode in scores] != list(range(interval, budget + 1, interval)):
        raise ValueError(f"{folder}: unexpected validation cadence")
    if not scores or any(not isfinite(cost) or cost < 0 for cost, _ in scores):
        raise ValueError(f"{folder}: invalid validation costs")
    cost, episode = min(scores)
    path = folder / f"episode_{episode:04d}.pt"
    if not path.is_file():
        raise ValueError(f"Selected checkpoint missing: {path}")
    return path, episode, cost


def compare(run, split="validation", device="cpu", output=None):
    experiment = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    config = experiment["config"]
    for name in {"validation", split}:
        if split_digest(name) != experiment["dataset_digests"][name]:
            raise ValueError(f"{name} data differs from the frozen experiment")
    instances = load_split(split)
    ids = {item.instance_id for item in instances}
    if split == "raw":
        import torch
        from src.dqn import greedy_action, load_checkpoint

        torch.set_num_threads(1)
    baseline_settings = experiment["atcs"]
    baselines = {
        "static_current": lambda item: static_sequence(item, "Static Current", 2),
        "atcs": lambda item: atcs(item, baseline_settings["k1"], baseline_settings["k2"]),
    }
    details, seed_rows, selected = [], [], []
    baseline_means = {}
    for name, generate in baselines.items():
        results = [evaluate_sequence(item, generate(item)) for item in instances]
        baseline_means[name] = mean(result.total_weighted_tardiness for result in results)
        details.extend({"budget": "", **result_row(item, "current", name, "", 1, result)}
                       for item, result in zip(instances, results))
    for seed in config["seeds"]:
        folder = run / f"seed_{seed}"
        metadata = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if (metadata["mode"] != "current" or metadata["seed"] != seed
                or metadata["hyperparameters"] != experiment["hyperparameters"]
                or metadata["device"] != experiment["hardware"]["device"]):
            raise ValueError(f"{folder}: experiment settings differ")
        for budget in config["budgets"]:
            path, episode, validation_cost = select_budget(folder, budget, config["validation_interval"])
            if split == "validation":
                with (folder / f"validation_{episode:04d}.csv").open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != len(ids) or {int(row["instance_id"]) for row in rows} != ids:
                    raise ValueError(f"{folder}: validation instance coverage differs")
                if mean(int(row["total_weighted_tardiness"]) for row in rows) != validation_cost:
                    raise ValueError(f"{folder}: validation CSV disagrees with training log")
            else:
                model, checkpoint = load_checkpoint(path, device)
                if (checkpoint["seed"] != seed or checkpoint["mode"] != "current"
                        or checkpoint["episodes"] != episode
                        or checkpoint["validation_mean_cost"] != validation_cost):
                    raise ValueError(f"{path}: checkpoint differs from validation selection")
                choose = partial(greedy_action, model)
                rows = [result_row(item, "current", "dqn", seed, 1,
                                   rollout(item, "current", checkpoint["K"], choose)[1])
                        for item in instances]
            cost = mean(int(row["total_weighted_tardiness"]) for row in rows)
            details.extend({"budget": budget, **row} for row in rows)
            seed_rows.append({"budget": budget, "seed": seed, "selected_episode": episode,
                              "validation_mean_cost": validation_cost, "evaluation_mean_cost": cost,
                              "checkpoint": path.relative_to(run).as_posix()})
            selected.append({**seed_rows[-1], "sha256": sha256(path.read_bytes()).hexdigest()})
    baseline_budget = config["budgets"][0]
    reference = {row["seed"]: row["evaluation_mean_cost"] for row in seed_rows
                 if row["budget"] == baseline_budget}
    reference_mean = mean(reference.values())
    summary = []
    for budget in config["budgets"]:
        group = [row for row in seed_rows if row["budget"] == budget]
        cost = mean(row["evaluation_mean_cost"] for row in group)
        summary.append({
            "budget": budget, "split": split, "instance_count": len(instances), "seed_count": len(group),
            "mean_cost": cost, "seed_population_std": pstdev(row["evaluation_mean_cost"] for row in group),
            "cost_difference_vs_1200": cost - reference_mean,
            "reduction_pct_vs_1200": 100 * (reference_mean - cost) / reference_mean if reference_mean else None,
            "static_current_mean_cost": baseline_means["static_current"], "atcs_mean_cost": baseline_means["atcs"],
        })
    output = output or run / "comparison" / split
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "budget_details.csv", seed_rows)
    write_csv(output / "budget_summary.csv", summary)
    write_csv(output / "evaluation_details.csv", details)
    write_json(output / "selection.json", {
        "selection_split": "validation", "evaluation_split": split, "atcs": baseline_settings,
        "seed_aggregation": "Mean of per-seed mean costs; std is population std across seed means.",
        "checkpoints": selected,
    })
    for row in summary:
        print(f"budget={row['budget']} {split}_cost={row['mean_cost']:.2f} "
              f"seed_std={row['seed_population_std']:.2f}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "raw"), default="validation")
    parser.add_argument("--device", default="cpu", help="Inference device for the optional official evaluation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        compare(args.run.resolve(), args.split, args.device, args.output)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot compare learning budgets: {error}\n")


if __name__ == "__main__":
    main()
