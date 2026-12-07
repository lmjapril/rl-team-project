"""Freeze validation choices, then run the three official CPU WTSDS experiments."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean, pstdev
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_decision_regret import EPISODES, MODEL_SEED, analyze_state, summarize_losses
from scripts.dqn_common import MODES, RESULTS, ROOT, STATIC, load_split, result_row, reward_scale, rollout, write_json
from scripts.evaluate_static import write_csv
from scripts.evaluate_tail_repair import TAIL_JOBS, repair_row, repair_tail, summarize_costs
from src.dispatch_rules import atcs, edd, minimum_setup, spt
from src.simulator import evaluate_sequence
from src.static_rules import RHO, URGENT_LIMIT, WEIGHTS, static_sequence

SEEDS = (42, 43, 44)
GRID = (0.5, 1.0, 2.0, 4.0, 8.0)
METRICS = ("total_weighted_tardiness", "total_setup_time", "makespan", "tardy_job_count")
COST = METRICS[0]
CONDITION = ("tau", "r", "eta")
IDENTITY = ("instance_id", *CONDITION)
REFERENCES = {"current": 213239.90, "urgent": 287253.40}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def split_digest(split):
    hashes = sha256()
    for path in sorted((ROOT / "data" / split / "wtsds").glob("*.instance")):
        hashes.update(path.name.encode())
        hashes.update(bytes.fromhex(digest(path)))
    return hashes.hexdigest()


def save_details(path, rows):
    """Verify the CSV round trip and return rows reconstructed from disk."""
    write_csv(path, rows)
    saved = read_csv(path)
    expected = [
        {key: "" if value is None else str(value) for key, value in row.items()}
        for row in rows
    ]
    require(saved == expected, f"{path}: detail CSV round trip differs")
    return saved


def tune_atcs(validation, output):
    detail, grid = [], []
    for k1, k2 in product(GRID, repeat=2):
        rows = [
            {**{key: getattr(item, key) for key in IDENTITY}, "k1": k1, "k2": k2,
             COST: evaluate_sequence(item, atcs(item, k1, k2)).total_weighted_tardiness}
            for item in validation
        ]
        detail.extend(rows)
        grid.append({"k1": k1, "k2": k2, "mean_cost": mean(row[COST] for row in rows)})
    path = output / "atcs_validation"
    groups = defaultdict(dict)
    for row in save_details(path / "details.csv", detail):
        groups[float(row["k1"]), float(row["k2"])][int(row["instance_id"])] = int(row[COST])
    ids = {item.instance_id for item in validation}
    require(len(groups) == 25 and all(set(costs) == ids for costs in groups.values())
            and len(detail) == 25 * len(ids), "ATCS validation coverage")
    require(grid == [{"k1": k1, "k2": k2, "mean_cost": mean(costs.values())}
                     for (k1, k2), costs in groups.items()], "ATCS validation summary")
    write_csv(path / "grid.csv", grid)
    return min(grid, key=lambda row: (row["mean_cost"], row["k1"], row["k2"]))


def training_selection(training, validation):
    import torch
    from src.dqn import DQNConfig, greedy_action, load_checkpoint

    torch.set_num_threads(1)
    K = reward_scale(training)
    checkpoints, progress = [], []
    for seed in SEEDS:
        order = list(training)
        Random(seed).shuffle(order)
        expected_ids = [item.instance_id for item in order]
        for mode in MODES:
            folder = RESULTS / f"cpu_seed{seed}" / f"full_{mode}"
            log = folder / "training.csv"
            rows = read_csv(log) if log.is_file() else []
            progress.append({"mode": mode, "seed": seed, "completed_episodes": len(rows)})
            if len(rows) < len(training) and seed != MODEL_SEED:
                continue
            require(len(rows) == len(training), f"{folder}: expected complete training")
            require([int(row["instance_id"]) for row in rows] == expected_ids,
                    f"{folder}: training instance order differs")
            evaluated = [(float(row["validation_mean_cost"]), int(row["episode"]))
                         for row in rows if row["validation_mean_cost"]]
            require([episode for _, episode in evaluated] == list(range(200, 1201, 200)),
                    f"{folder}: validation cadence differs")
            cost, episodes = min(evaluated)
            path = folder / f"episode_{episodes:04d}.pt"
            model, metadata = load_checkpoint(path)
            selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
            expected = {
                "seed": seed, "mode": mode, "episodes": episodes, "K": K,
                "device": "cpu", "cpu_threads": 1, "requested_episodes": 1200,
                "validation_interval": 200, "validation_epsilon": 0.0,
                "hyperparameters": asdict(DQNConfig()), "validation_mean_cost": cost,
            }
            require(all(metadata[key] == selected[key] == value for key, value in expected.items())
                    and selected["checkpoint"] == path.name, f"{path}: checkpoint metadata differs")
            choose = partial(greedy_action, model)
            costs = {
                item.instance_id: rollout(item, mode, K, choose)[1].total_weighted_tardiness
                for item in validation
            }
            saved = read_csv(folder / f"validation_{episodes:04d}.csv")
            require(len(saved) == len(costs) and
                    {int(row["instance_id"]): int(row[COST]) for row in saved} == costs
                    and mean(costs.values()) == cost, f"{path}: validation scores differ")
            if seed == MODEL_SEED:
                require(episodes == EPISODES[mode] and round(cost, 2) == REFERENCES[mode],
                        f"{path}: seed-42 validation reference differs")
            checkpoints.append({**expected, "path": path.relative_to(ROOT).as_posix(),
                                "sha256": digest(path)})
    return checkpoints, progress


def prepare(output):
    seen = set()
    training = load_split("train", seen)
    validation = load_split("validation", seen)
    load_split("raw", seen)
    checkpoints, progress = training_selection(training, validation)
    output.mkdir(parents=True, exist_ok=False)
    selected = tune_atcs(validation, output)
    config = {
        "split_digests": {split: split_digest(split) for split in ("train", "validation", "raw")},
        "atcs": selected,
        "static_weight_ids": {"current": STATIC["current"][1], "all": 0, "urgent": STATIC["urgent"][1]},
        "weight_vectors": WEIGHTS, "urgent_rho": RHO, "urgent_limit": URGENT_LIMIT,
        "dqn": checkpoints, "training_progress": progress,
        "random_seeds": list(range(91000, 91010)),
        "random_stream": "One stream per mode and seed, consumed in sorted instance filename order.",
        "analysis": {"seed": MODEL_SEED, "remaining_jobs": TAIL_JOBS,
                     "regret_prefix": "Static Current", "regret_prefix_weight_id": 2,
                     "repair_policies": ["static_current", "dqn_current"], "repair_preserve_ties": True},
    }
    write_json(output / "settings.json", config)
    print(json.dumps({"atcs_validation": selected, "training_progress": progress}, indent=2))


def load_frozen_models(config):
    import torch
    from src.dqn import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    require(config["weight_vectors"] == [list(weights) for weights in WEIGHTS]
            and config["urgent_rho"] == RHO and config["urgent_limit"] == URGENT_LIMIT
            and config["static_weight_ids"] == {"current": 2, "all": 0, "urgent": 0}
            and config["analysis"] == {"seed": MODEL_SEED, "remaining_jobs": TAIL_JOBS,
                                       "regret_prefix": "Static Current", "regret_prefix_weight_id": 2,
                                       "repair_policies": ["static_current", "dqn_current"],
                                       "repair_preserve_ties": True}, "Frozen rules differ from code")
    models = {mode: {} for mode in MODES}
    for entry in config["dqn"]:
        path = ROOT / entry["path"]
        require(digest(path) == entry["sha256"], f"{path}: checkpoint hash differs")
        model, metadata = load_checkpoint(path)
        require(all(metadata[key] == value for key, value in entry.items()
                    if key not in ("path", "sha256")), f"{path}: frozen metadata differs")
        mode, seed = entry["mode"], entry["seed"]
        require(seed not in models[mode], f"{path}: duplicate mode and seed")
        models[mode][seed] = (partial(greedy_action, model), entry["K"])
    return models


def baseline_rows(instances, config, models):
    seeds = config["random_seeds"]
    generators = {mode: [Random(seed) for seed in seeds] for mode in MODES}
    atcs_settings = config["atcs"]
    rules = {"edd": edd, "spt": spt, "minimum_setup": minimum_setup,
             "atcs": partial(atcs, k1=atcs_settings["k1"], k2=atcs_settings["k2"])}
    repair_inputs = []
    rows = []
    for item in instances:
        for name, generate in rules.items():
            rows.append(result_row(item, "", name, "", 1, evaluate_sequence(item, generate(item))))
        for mode, weight_id in config["static_weight_ids"].items():
            result = evaluate_sequence(item, static_sequence(item, f"Static {mode.title()}", weight_id))
            rows.append(result_row(item, mode, f"static_{mode}", "", 1, result))
            if mode == "current":
                repair_inputs.append((item, "static_current", result))
        for mode in MODES:
            for repetition, (seed, rng) in enumerate(zip(seeds, generators[mode]), 1):
                _, result = rollout(item, mode, 1, lambda _: rng.randrange(len(WEIGHTS)))
                rows.append(result_row(item, mode, f"random_weighted_{mode}", seed, repetition, result))
            for seed, (choose, K) in models[mode].items():
                _, result = rollout(item, mode, K, choose)
                rows.append(result_row(item, mode, f"dqn_{mode}", seed, 1, result))
                if mode == "current" and seed == config["analysis"]["seed"]:
                    repair_inputs.append((item, "dqn_current", result))
    return rows, repair_inputs


def verify_coverage(rows, instances, group_keys, expected_groups):
    expected = {str(item.instance_id): tuple(str(getattr(item, key)) for key in CONDITION)
                for item in instances}
    groups = defaultdict(dict)
    for row in rows:
        group = tuple(row[key] for key in group_keys)
        key = row["instance_id"]
        require(key in expected and expected[key] == tuple(row[col] for col in CONDITION)
                and key not in groups[group], f"Invalid or duplicate row for {group}, instance {key}")
        groups[group][key] = row
    require(set(groups) == set(expected_groups) and all(set(rows) == set(expected) for rows in groups.values()),
            f"Unexpected or missing groups or instances for {group_keys}")
    return groups


def paired_row(left, right, left_seed, right_seed, left_costs, right_costs):
    deltas = [value - right_costs[key] for key, value in left_costs.items()]
    baseline = sum(right_costs.values())
    return {
        "left": left, "right": right, "left_seed": left_seed, "right_seed": right_seed,
        "mean_cost_difference": float(mean(deltas)),
        "improvement_fraction": float(-sum(deltas) / baseline) if baseline else None,
        "wins": sum(delta < 0 for delta in deltas), "ties": deltas.count(0),
        "losses": sum(delta > 0 for delta in deltas),
    }


def summarize_baselines(output, rows, instances, config, models):
    expected = [(name, "", "1") for name in
                ("edd", "spt", "minimum_setup", "atcs", "static_current", "static_all", "static_urgent")]
    for mode in MODES:
        expected.extend((f"random_weighted_{mode}", str(seed), str(i))
                        for i, seed in enumerate(config["random_seeds"], 1))
        expected.extend((f"dqn_{mode}", str(seed), "1") for seed in models[mode])
    verify_coverage(rows, instances, ("policy", "seed", "repetition"), expected)
    samples = defaultdict(lambda: defaultdict(list))
    for row in rows:
        seed = row["seed"] if row["policy"].startswith("dqn_") else ""
        samples[row["policy"], seed][row["instance_id"]].append(row)

    means, costs = [], {}
    for (policy, seed), by_id in sorted(samples.items()):
        groups = defaultdict(list)
        costs[policy, seed] = {}
        for instance_id, repeats in by_id.items():
            values = {metric: mean(Fraction(int(row[metric])) for row in repeats) for metric in METRICS}
            costs[policy, seed][instance_id] = values[COST]
            groups[("", "", "")].append(values)
            groups[tuple(repeats[0][key] for key in CONDITION)].append(values)
        for condition, group in sorted(groups.items()):
            means.append({"policy": policy, "seed": seed, **dict(zip(CONDITION, condition)),
                          "instance_count": len(group),
                          **{metric: float(mean(row[metric] for row in group)) for metric in METRICS}})
    write_csv(output / "means.csv", means)
    paired = []

    def compare(left, right, left_seed="", right_seed="", pool=None):
        def values(policy, seed):
            if pool is None or not policy.startswith("dqn_"):
                return costs[policy, seed]
            return {key: mean(costs[policy, str(s)][key] for s in pool) for key in costs[policy, str(pool[0])]}
        paired.append(paired_row(left, right, left_seed, right_seed,
                                 values(left, left_seed), values(right, right_seed)))

    common = sorted(models["current"].keys() & models["urgent"].keys())
    for mode in MODES:
        for seed in sorted(models[mode]):
            for right in (f"static_{mode}", f"random_weighted_{mode}", "atcs"):
                compare(f"dqn_{mode}", right, str(seed))
        pool = sorted(models[mode])
        if len(pool) > 1:
            for right in (f"static_{mode}", f"random_weighted_{mode}", "atcs"):
                compare(f"dqn_{mode}", right, "+".join(map(str, pool)), pool=pool)
    for seed in common:
        compare("dqn_urgent", "dqn_current", str(seed), str(seed))
    if len(common) > 1:
        label = "+".join(map(str, common))
        compare("dqn_urgent", "dqn_current", label, label, pool=common)
    compare("static_urgent", "static_all")
    compare("static_urgent", "static_current")
    write_csv(output / "paired.csv", paired)
    overall = [row for row in means if row["tau"] == ""]
    across_seeds = {}
    for mode in MODES:
        group = [row for row in overall if row["policy"] == f"dqn_{mode}"]
        across_seeds[mode] = {
            "seeds": [int(row["seed"]) for row in group],
            "metrics": {
                metric: {"mean": mean(row[metric] for row in group),
                         "population_stddev": pstdev(row[metric] for row in group)}
                for metric in METRICS
            },
        }
    return {
        "overall_means": overall, "across_seeds": across_seeds, "paired": paired,
        "paired_dqn_mode_seeds": common,
        "static_comparison": "Urgent and All share ID 0. Current uses validation-selected ID 2.",
    }


def evaluate_regret(output, instances, policies, config):
    seed = config["analysis"]["seed"]
    remaining = config["analysis"]["remaining_jobs"]
    models = {mode: policies[mode][seed] for mode in MODES}
    details = [row for item in instances for row in analyze_state(item, remaining, models)]
    saved = save_details(output / "details.csv", details)
    groups = verify_coverage(saved, instances, ("mode",), [(mode,) for mode in MODES])
    coverage, modes = {}, {}
    for mode in MODES:
        rows = groups[mode,]
        coverage[mode] = {key for key, row in rows.items() if row["contains_optimal_first_job"] == "True"}
        losses = []
        for key, row in rows.items():
            menu = set(row["menu_jobs"].split())
            optimal = set(row["optimal_first_jobs"].split())
            require(row["dqn_job_id"] in menu and int(row["menu_size"]) == len(menu)
                    and menu == {row[f"weight_{i}_job"] for i in range(len(WEIGHTS))}
                    and bool(menu & optimal) == (key in coverage[mode]), f"Invalid candidate menu for {key}")
            values = {loss: int(row[loss]) for loss in ("menu_loss", "selection_loss", "total_loss")}
            require(values["menu_loss"] + values["selection_loss"] == values["total_loss"],
                    f"Invalid loss decomposition for {key}, {mode}")
            losses.append(values)
        modes[mode] = {"losses": summarize_losses(losses),
                       "optimal_first_job_covered_count": len(coverage[mode]),
                       "optimal_first_job_coverage_fraction": len(coverage[mode]) / len(rows)}
    pairs = []
    for item in instances:
        key = str(item.instance_id)
        current, urgent = (groups[mode,][key] for mode in MODES)
        for column in ("observation", "prefix_sequence", "remaining_jobs", "current_time",
                       "previous_job_id", "C_all", "optimal_first_jobs", "forced_first_costs"):
            require(current[column] == urgent[column], f"Different shared state or exact solution for {key}")
        pairs.append({**{column: current[column] for column in IDENTITY},
                      "current_contains_optimal": key in coverage["current"],
                      "urgent_contains_optimal": key in coverage["urgent"],
                      "urgent_minus_current_menu_loss": int(urgent["menu_loss"]) - int(current["menu_loss"])})
    save_details(output / "paired.csv", pairs)
    return {
        "scope": "First job choice from a shared late state after 53 Static Current ID 2 jobs.",
        "instance_count": len(instances), "modes": modes,
        "current_only_coverage": len(coverage["current"] - coverage["urgent"]),
        "urgent_only_coverage": len(coverage["urgent"] - coverage["current"]),
    }


def evaluate_repair(output, instances, originals, baseline, config):
    remaining = config["analysis"]["remaining_jobs"]
    policies = config["analysis"]["repair_policies"]
    frozen_seed = str(config["analysis"]["seed"])
    rows, timing = [], {}
    for policy in policies:
        inputs = [(item, original) for item, label, original in originals if label == policy]
        start = perf_counter()
        results = [repair_tail(item, original, remaining) for item, original in inputs]
        elapsed = perf_counter() - start
        timing[policy] = {"instances": len(inputs), "elapsed_seconds": elapsed,
                          "seconds_per_instance": elapsed / len(inputs)}
        rows.extend(repair_row(item, policy, original, *result, remaining)
                    for (item, original), result in zip(inputs, results))
    saved = save_details(output / "details.csv", rows)
    groups = verify_coverage(saved, instances, ("policy",), [(policy,) for policy in policies])
    before = {(row["policy"], row["instance_id"]): row for row in baseline
              if (row["policy"], row["seed"]) in (("static_current", ""), ("dqn_current", frozen_seed))}
    costs = {}
    for row in saved:
        key = row["policy"], row["instance_id"]
        reference = before[key]
        original = row["before_sequence"].split()
        repaired = row["after_sequence"].split()
        require(row["before_sequence"] == reference["job_sequence"]
                and all(row[f"before_{metric}"] == reference[metric] for metric in METRICS)
                and original[:-remaining] == repaired[:-remaining]
                and sorted(map(int, repaired)) == list(range(60))
                and int(row["after_" + COST]) <= int(row["before_" + COST])
                and (row["after_" + COST] != row["before_" + COST] or original == repaired),
                f"Invalid or inconsistent repair for {key}")
        costs[key] = {field: int(row[field]) for field in
                      ("before_" + COST, "after_" + COST, "cost_reduction")}
    pairs = []
    for item in instances:
        key = str(item.instance_id)
        static = costs["static_current", key]
        dqn = costs["dqn_current", key]
        before_gap = dqn["before_" + COST] - static["before_" + COST]
        after_gap = dqn["after_" + COST] - static["after_" + COST]
        pairs.append({**{column: getattr(item, column) for column in IDENTITY},
                      "before_gap": before_gap, "after_gap": after_gap, "gap_change": after_gap - before_gap})
    saved_pairs = save_details(output / "paired.csv", pairs)
    gaps = {key: [int(row[key]) for row in saved_pairs] for key in ("before_gap", "after_gap", "gap_change")}
    return {
        "instance_count": len(instances),
        "policies": {policy: summarize_costs([costs[policy, key] for key in groups[policy,]])
                     for policy in policies},
        "paired_dqn_minus_static": {**{f"mean_{key}": mean(values) for key, values in gaps.items()},
                                    "gap_increased": sum(value > 0 for value in gaps["gap_change"])},
        "timing": {
            "clock": "time.perf_counter",
            "scope": "One batch per policy. Prefix extraction, exact suffix solve and schedule "
                     "re-evaluation when improved. CPU, one PyTorch thread. Initial schedule generation "
                     "and evaluation, checkpoint loading, verification and file I/O are outside the timer.",
            "policies": timing,
        },
    }


def official(settings, output):
    config = json.loads(settings.read_text(encoding="utf-8"))
    require(split_digest("raw") == config["split_digests"]["raw"], "Official data hash differs")
    instances = load_split("raw")
    models = load_frozen_models(config)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "settings.json", config)
    rows, originals = baseline_rows(instances, config, models)
    baseline = output / "A_baselines"
    saved = save_details(baseline / "details.csv", rows)
    a = summarize_baselines(baseline, saved, instances, config, models)
    write_json(baseline / "summary.json", a)
    regret = output / "B_decision_regret"
    b = evaluate_regret(regret, instances, models, config)
    write_json(regret / "summary.json", b)
    repair = output / "C_tail_repair"
    c = evaluate_repair(repair, instances, originals, saved, config)
    write_json(repair / "summary.json", c)
    print(json.dumps({"A": a, "B": b, "C": c}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Select on generated validation and save settings before evaluation")
    commands.add_parser("official", help="Run official experiments with previously saved settings")
    commands.choices["official"].add_argument("--settings", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        official(args.settings, args.output)


if __name__ == "__main__":
    main()
