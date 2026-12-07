"""Evaluate exact last-seven-job repair on generated WTSDS validation."""

import argparse
from functools import partial
from pathlib import Path
from statistics import mean, median
import sys
from time import process_time_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dqn_common import RESULTS, ROOT, STATIC, rollout_sequence, write_json
from scripts.evaluate_static import load_validation, write_csv
from src.exact_suffix import solve_suffix
from src.simulator import evaluate_sequence
from src.static_rules import WEIGHTS, static_sequence


TAIL_JOBS = 7
STATIC_METHOD, WEIGHT_ID = STATIC["current"]
POLICIES = (STATIC_METHOD, "DQN Current")
CHECKPOINT = RESULTS / "cpu_seed42" / "full_current" / "episode_0400.pt"
TIMING = {
    "generation_cpu_ms": "Generate the original sequence, including DQN environment steps and inference.",
    "repair_cpu_ms": "Extract prefix state and costs, solve exactly, and assemble and evaluate the "
                     "full schedule when improved. On ties reuse the original evaluation.",
    "excluded": "Checkpoint loading, initial full evaluation, repair checks, aggregation and file I/O.",
}


def repair_tail(instance, original, tail_jobs):
    prefix = original.jobs[:-tail_jobs]
    last = prefix[-1]
    prefix_cost = sum(job.weighted_tardiness for job in prefix)
    before = tuple(job.job_id for job in original.jobs[-tail_jobs:])
    before_cost = original.total_weighted_tardiness - prefix_cost
    best = solve_suffix(instance, last.completion_time, last.job_id, before).best
    repaired = original
    if best.cost < before_cost:
        repaired = evaluate_sequence(instance, job_ids(prefix) + best.sequence)
    return repaired, prefix_cost, before_cost, best.cost


def job_ids(jobs):
    return tuple(job.job_id for job in jobs)


def evaluate_policy(instance, policy, generate):
    start = process_time_ns()
    sequence = generate(instance)
    generation_ms = (process_time_ns() - start) / 1_000_000
    original = evaluate_sequence(instance, sequence)

    start = process_time_ns()
    repaired, prefix_cost, before_tail_cost, after_tail_cost = repair_tail(
        instance, original, TAIL_JOBS
    )
    repair_ms = (process_time_ns() - start) / 1_000_000
    return repair_row(
        instance, policy, original, repaired, prefix_cost, before_tail_cost, after_tail_cost,
        TAIL_JOBS, timing={"generation_cpu_ms": generation_ms, "repair_cpu_ms": repair_ms},
    )


def repair_row(instance, policy, original, repaired, prefix_cost, before_tail_cost,
               after_tail_cost, tail_jobs, *, timing=None):
    repaired_sequence = job_ids(repaired.jobs)
    before_tail = job_ids(original.jobs[-tail_jobs:])
    after_tail = repaired_sequence[-tail_jobs:]
    reduction = original.total_weighted_tardiness - repaired.total_weighted_tardiness
    if (repaired.jobs[:-tail_jobs] != original.jobs[:-tail_jobs]
            or sorted(before_tail) != sorted(after_tail)
            or repaired.total_weighted_tardiness != prefix_cost + after_tail_cost
            or reduction < 0 or (reduction == 0 and before_tail != after_tail)):
        raise RuntimeError(f"Invalid tail repair for instance {instance.instance_id}, {policy}")

    last = original.jobs[-tail_jobs - 1]
    row = {
        "instance_id": instance.instance_id, "tau": instance.tau, "r": instance.r,
        "eta": instance.eta, "policy": policy, "cost_reduction": reduction,
        "prefix_completion_time": last.completion_time, "prefix_last_job_id": last.job_id,
        "prefix_cost": prefix_cost, "before_tail_cost": before_tail_cost,
        "after_tail_cost": after_tail_cost,
        "before_tail_sequence": " ".join(map(str, before_tail)),
        "after_tail_sequence": " ".join(map(str, after_tail)),
        **(timing or {}),
    }
    for stage, result in (("before", original), ("after", repaired)):
        row[f"{stage}_sequence"] = " ".join(map(str, job_ids(result.jobs)))
        for metric in ("total_weighted_tardiness", "total_setup_time", "makespan", "tardy_job_count"):
            row[f"{stage}_{metric}"] = getattr(result, metric)
    return row


def summarize(rows):
    return {
        **summarize_costs(rows),
        "median_generation_cpu_ms": median(row["generation_cpu_ms"] for row in rows),
        "median_repair_cpu_ms": median(row["repair_cpu_ms"] for row in rows),
    }


def summarize_costs(rows):
    reductions = [row["cost_reduction"] for row in rows]
    return {
        "mean_before_cost": mean(row["before_total_weighted_tardiness"] for row in rows),
        "mean_after_cost": mean(row["after_total_weighted_tardiness"] for row in rows),
        "mean_cost_reduction": mean(reductions),
        "improved": sum(value > 0 for value in reductions),
        "tied": reductions.count(0),
        "worsened": sum(value < 0 for value in reductions),
    }


def run(args):
    import torch
    from src.dqn import greedy_action, load_checkpoint

    instances = load_validation(args.validation)
    if args.instance_ids is not None:
        by_id = {item.instance_id: item for item in instances}
        if len(set(args.instance_ids)) != len(args.instance_ids):
            raise ValueError("Duplicate requested instance IDs")
        unknown = set(args.instance_ids) - by_id.keys()
        if unknown:
            raise ValueError(f"Unknown instance IDs: {sorted(unknown)}")
        instances = [by_id[item] for item in args.instance_ids]

    torch.set_num_threads(1)
    model, metadata = load_checkpoint(args.checkpoint)
    expected = {"mode": "current", "seed": 42, "episodes": 400,
                "device": "cpu", "validation_epsilon": 0.0}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{args.checkpoint}: expected checkpoint metadata {expected}")
    choose = partial(greedy_action, model)

    def generate_static(instance):
        return static_sequence(instance, STATIC_METHOD, WEIGHT_ID)

    def generate_dqn(instance):
        _, sequence, _ = rollout_sequence(instance, "current", metadata["K"], choose)
        return sequence

    static_rows, dqn_rows, pairs = [], [], []
    for instance in instances:
        static = evaluate_policy(instance, POLICIES[0], generate_static)
        dqn = evaluate_policy(instance, POLICIES[1], generate_dqn)
        static_rows.append(static)
        dqn_rows.append(dqn)
        before = dqn["before_total_weighted_tardiness"] - static["before_total_weighted_tardiness"]
        after = dqn["after_total_weighted_tardiness"] - static["after_total_weighted_tardiness"]
        pairs.append({
            "instance_id": instance.instance_id, "tau": instance.tau, "r": instance.r,
            "eta": instance.eta, "before_gap": before, "after_gap": after,
            "gap_change": after - before,
        })

    policy_summary = dict(zip(POLICIES, map(summarize, (static_rows, dqn_rows))))
    summary = {
        "validation_path": str(args.validation), "instance_count": len(instances),
        "selected_instance_ids": [item.instance_id for item in instances],
        "prefix_jobs": 60 - TAIL_JOBS, "tail_jobs": TAIL_JOBS,
        "static_weight_id": WEIGHT_ID, "static_weights": WEIGHTS[WEIGHT_ID],
        "checkpoint": {"path": str(args.checkpoint), **expected, "K": metadata["K"],
                       "checkpoint_validation_mean_cost": metadata["validation_mean_cost"],
                       "evaluation_cpu_threads": torch.get_num_threads()},
        "timing": TIMING, "policies": policy_summary,
        "paired_dqn_minus_static": {
            f"mean_{key}": mean(pair[key] for pair in pairs)
            for key in ("before_gap", "after_gap", "gap_change")
        },
    }
    if args.instance_ids is None:
        summary["original_mean_reference_check"] = {
            policy: {"expected": reference,
                     "matches_to_two_decimals": round(policy_summary[policy]["mean_before_cost"], 2)
                     == reference}
            for policy, reference in zip(POLICIES, (205900.99, 213239.90))
        }
    write_csv(args.output / "details.csv", static_rows + dqn_rows)
    write_csv(args.output / "paired.csv", pairs)
    write_json(args.output / "summary.json", summary)
    print(f"{len(instances)} instances, {len(static_rows) + len(dqn_rows)} policy rows in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=ROOT / "data" / "validation" / "wtsds")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instance-ids", type=int, nargs="+")
    args = parser.parse_args()
    try:
        run(args)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot evaluate exact tail repair: {error}\n")


if __name__ == "__main__":
    main()
