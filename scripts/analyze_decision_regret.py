"""Measure exact decision regret on shared late states from generated validation."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dqn_common import MODES, RESULTS, ROOT, STATIC, load_split, write_json
from scripts.evaluate_dqn import load_policies
from scripts.evaluate_static import write_csv
from src.exact_suffix import MAX_SUFFIX_JOBS, solve_suffix
from src.scheduling_env import SchedulingEnv
from src.static_rules import WEIGHTS, candidate_features, job_rates, select_candidate


MODEL_SEED = 42
EPISODES = {"current": 400, "urgent": 600}
LOSSES = ("menu_loss", "selection_loss", "total_loss")


def sample_validation(instances, seed):
    groups = defaultdict(list)
    for instance in sorted(instances, key=lambda item: item.instance_id):
        groups[instance.tau, instance.r, instance.eta].append(instance)
    rng = Random(seed)
    return [
        item for condition in sorted(groups)
        for item in sorted(rng.sample(groups[condition], 2), key=lambda item: item.instance_id)
    ]


def job_list(jobs):
    return " ".join(map(str, jobs))


def analyze_state(instance, suffix_size, policies):
    env = SchedulingEnv("current", K=policies["current"][1])
    observation = env.reset(instance)
    for _ in range(instance.job_count - suffix_size):
        observation, _, _, info = env.step(STATIC["current"][1])
    prefix = env.sequence
    current_time = info["completion_time"]
    previous = prefix[-1]
    remaining = sorted(set(range(instance.job_count)).difference(prefix))
    features = candidate_features(instance, remaining, previous, current_time, job_rates(instance))
    exact = solve_suffix(instance, current_time, previous, remaining)
    shared = {
        "instance_id": instance.instance_id, "tau": instance.tau, "r": instance.r,
        "eta": instance.eta, "current_time": current_time, "previous_job_id": previous,
        "prefix_sequence": job_list(prefix), "remaining_jobs": job_list(remaining),
        "observation": job_list(observation), "C_all": exact.best.cost,
        "optimal_suffix": job_list(exact.best.sequence),
        "optimal_first_jobs": job_list(exact.optimal_first_jobs),
        "forced_first_costs": " ".join(
            f"{job}:{result.cost}" for job, result in exact.by_first_job.items()
        ),
    }
    rows = []
    for mode in MODES:
        recommendations = {
            weight_id: remaining[select_candidate(
                instance, remaining, features, STATIC[mode][0], weight_id
            )]
            for weight_id in range(len(WEIGHTS))
        }
        menu = set(recommendations.values())
        choose = policies[mode][0]
        weight_id = choose(observation)
        chosen_job = recommendations[weight_id]
        best_menu = min((exact.by_first_job[job] for job in menu),
                        key=lambda result: (result.cost, result.sequence))
        chosen_suffix = exact.by_first_job[chosen_job]
        menu_loss = best_menu.cost - exact.best.cost
        selection_loss = chosen_suffix.cost - best_menu.cost
        total_loss = chosen_suffix.cost - exact.best.cost
        contains_optimal = bool(menu.intersection(exact.optimal_first_jobs))
        if (chosen_job not in menu or min(menu_loss, selection_loss) < 0
                or menu_loss + selection_loss != total_loss
                or contains_optimal != (menu_loss == 0)):
            raise RuntimeError(f"Invalid regret decomposition for {instance.instance_id}, {mode}")
        rows.append({
            **shared, "mode": mode,
            **{f"weight_{action}_job": job for action, job in recommendations.items()},
            "menu_jobs": job_list(sorted(menu)), "menu_size": len(menu),
            "contains_optimal_first_job": contains_optimal,
            "dqn_weight_id": weight_id, "dqn_job_id": chosen_job,
            "C_menu": best_menu.cost, "C_chosen": chosen_suffix.cost,
            "menu_suffix": job_list(best_menu.sequence),
            "chosen_suffix": job_list(chosen_suffix.sequence),
            "menu_loss": menu_loss, "selection_loss": selection_loss, "total_loss": total_loss,
        })
    return rows


def summarize_losses(rows):
    summary = {}
    for name in LOSSES:
        values = [row[name] for row in rows]
        summary[name] = {
            "mean": mean(values),
            "median": median(values),
            "zero_fraction": values.count(0) / len(values),
        }
    return summary


def run(args):
    args.baselines_only = False
    loaded = load_policies(args)
    policies = {}
    checkpoints = {}
    for mode in MODES:
        if set(loaded[mode]) != {MODEL_SEED}:
            raise ValueError(f"{mode}: expected checkpoint seed {MODEL_SEED}")
        choose, scale, path, episodes = loaded[mode][MODEL_SEED]
        if episodes != EPISODES[mode]:
            raise ValueError(f"{path}: expected {EPISODES[mode]} episodes")
        policies[mode] = (choose, scale)
        path = path.resolve()
        checkpoints[mode] = {
            "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
            "seed": MODEL_SEED, "episodes": episodes, "K": scale,
            "device": "cpu", "epsilon": 0.0,
        }

    instances = sample_validation(load_split("validation"), args.seed)
    rows, pairs = [], []
    for instance in instances:
        current, urgent = analyze_state(instance, args.remaining, policies)
        rows.extend((current, urgent))
        pairs.append({
            "instance_id": instance.instance_id, "tau": instance.tau, "r": instance.r,
            "eta": instance.eta,
            "current_contains_optimal": current["contains_optimal_first_job"],
            "urgent_contains_optimal": urgent["contains_optimal_first_job"],
            "coverage_changed": (
                current["contains_optimal_first_job"] != urgent["contains_optimal_first_job"]
            ),
            "current_menu_loss": current["menu_loss"], "urgent_menu_loss": urgent["menu_loss"],
            "urgent_minus_current_menu_loss": urgent["menu_loss"] - current["menu_loss"],
        })

    output = args.output
    write_csv(output / "details.csv", rows)
    write_csv(output / "paired.csv", pairs)
    deltas = [pair["urgent_minus_current_menu_loss"] for pair in pairs]
    mode_summary = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        mode_summary[mode] = {
            "losses": summarize_losses(mode_rows),
            "optimal_first_job_covered_count": sum(
                row["contains_optimal_first_job"] for row in mode_rows
            ),
            "menu_size_counts": dict(sorted(Counter(row["menu_size"] for row in mode_rows).items())),
        }
    write_json(output / "summary.json", {
        "split": "data/validation/wtsds",
        "instance_count": len(instances),
        "sample_seed": args.seed,
        "selected_instance_ids": [item.instance_id for item in instances],
        "prefix_method": STATIC["current"][0],
        "prefix_weight_id": STATIC["current"][1],
        "prefix_jobs": 60 - args.remaining,
        "remaining_jobs": args.remaining,
        "checkpoints": checkpoints,
        "modes": mode_summary,
        "paired": {
            "coverage_changed": sum(pair["coverage_changed"] for pair in pairs),
            "current_only_coverage": sum(pair["coverage_changed"] and pair["current_contains_optimal"]
                                         for pair in pairs),
            "urgent_only_coverage": sum(pair["coverage_changed"] and pair["urgent_contains_optimal"]
                                        for pair in pairs),
            "mean_urgent_minus_current_menu_loss": mean(deltas),
            "median_urgent_minus_current_menu_loss": median(deltas),
            "urgent_lower_menu_loss": sum(delta < 0 for delta in deltas),
            "same_menu_loss": deltas.count(0),
            "urgent_higher_menu_loss": sum(delta > 0 for delta in deltas),
        },
    })
    print(f"{len(instances)} validation states, {len(rows)} mode rows in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode, episodes in EPISODES.items():
        path = RESULTS / "cpu_seed42" / f"full_{mode}" / f"episode_{episodes:04d}.pt"
        parser.add_argument(f"--{mode}", type=Path, nargs=1, default=[path],
                            help="Seed-42 checkpoint or run directory")
    parser.add_argument("--seed", type=int, default=42, help="Stratified sampling seed")
    parser.add_argument("--remaining", type=int, choices=range(1, MAX_SUFFIX_JOBS + 1),
                        default=MAX_SUFFIX_JOBS)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "decision_regret")
    args = parser.parse_args()
    try:
        run(args)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot analyze decision regret: {error}\n")


if __name__ == "__main__":
    main()
