"""Evaluate fixed-weight rules on the validation set or smoke-test one instance."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_validation import (
    CONDITIONS, JOB_COUNT, PER_CONDITION, instance_content, official_contents,
)
from src.simulator import evaluate_sequence
from src.static_rules import METHODS, WEIGHTS, static_sequence
from src.wtsds import load_instance


def load_validation(folder):
    instances = [load_instance(path) for path in sorted(folder.glob("*.instance"))]
    conditions = Counter((item.tau, item.r, item.eta) for item in instances)
    if conditions != dict.fromkeys(CONDITIONS, PER_CONDITION):
        raise ValueError("Expected 20 validation instances for each of the 12 conditions")
    if any(item.job_count != JOB_COUNT for item in instances):
        raise ValueError("Expected 60 jobs in every validation instance")
    if len({item.instance_id for item in instances}) != len(instances):
        raise ValueError("Duplicate validation instance IDs")
    contents = {instance_content(item) for item in instances}
    if len(contents) != len(instances) or contents & official_contents():
        raise ValueError("Duplicate job and setup data within validation or against official originals")
    return instances


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(instances, weight_ids):
    rows = []
    costs = {}
    for weight_id in weight_ids:
        for method in METHODS:
            method_costs = []
            for item in instances:
                result = evaluate_sequence(item, static_sequence(item, method, weight_id))
                method_costs.append(result.total_weighted_tardiness)
                rows.append({
                    "instance_id": item.instance_id, "tau": item.tau, "r": item.r, "eta": item.eta,
                    "method": method, "weight_id": weight_id,
                    "total_weighted_tardiness": result.total_weighted_tardiness,
                    "total_setup_time": result.total_setup_time,
                    "makespan": result.makespan, "tardy_job_count": result.tardy_job_count,
                })
            costs[weight_id, method] = method_costs
    return rows, costs


def summarize(costs):
    current, all_jobs, urgent = METHODS
    rows = []
    for weight_id, (a, b, c) in enumerate(WEIGHTS):
        deltas = [
            urgent_cost - all_cost
            for urgent_cost, all_cost in zip(costs[weight_id, urgent], costs[weight_id, all_jobs])
        ]
        count = len(deltas)
        rows.append({
            "weight_id": weight_id, "a": a, "b": b, "c": c, "instance_count": count,
            "current_mean_cost": sum(costs[weight_id, current]) / count,
            "all_mean_cost": sum(costs[weight_id, all_jobs]) / count,
            "urgent_mean_cost": sum(costs[weight_id, urgent]) / count,
            "urgent_minus_all_mean": sum(deltas) / count,
            "urgent_wins": sum(delta < 0 for delta in deltas),
            "ties": deltas.count(0),
            "urgent_losses": sum(delta > 0 for delta in deltas),
        })
    count = rows[0]["instance_count"]
    selections = []
    for method in METHODS:
        total, weight_id = min(
            (sum(costs[index, method]), index) for index in range(len(WEIGHTS))
        )
        selections.append({
            "method": method, "weight_id": weight_id, "validation_mean_cost": total / count
        })
    return rows, selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="validation directory or single smoke-test file")
    parser.add_argument("output", type=Path, help="instance-level CSV")
    args = parser.parse_args()
    output = args.output
    validation = args.input.is_dir()
    summary = output.with_name(f"{output.stem}_summary.csv")
    selected = output.with_name(f"{output.stem}_selected.csv")
    outputs = (output, summary, selected) if validation else (output,)
    try:
        for path in outputs:
            if path.suffix.lower() != ".csv":
                raise ValueError("Output path must end in .csv")
            if path.resolve() == args.input.resolve() or (
                path.exists() and args.input.exists() and path.samefile(args.input)
            ):
                raise ValueError("CSV output must be different from the input")
        instances = load_validation(args.input) if validation else [load_instance(args.input)]
        rows, costs = evaluate(instances, range(len(WEIGHTS)) if validation else (0,))
        write_csv(output, rows)
        print(f"{len(rows)} result rows: {output}")
        if validation:
            summary_rows, selections = summarize(costs)
            write_csv(summary, summary_rows)
            write_csv(selected, selections)
            print(f"Validation comparison: {summary}")
            print(f"Validation weight selections: {selected}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
