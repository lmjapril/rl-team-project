"""Evaluate an earliest-due-date sequence and export one CSV row per job."""

import argparse
import csv
import sys
from dataclasses import asdict, fields
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulator import JobEvaluation, evaluate_sequence
from src.wtsds import load_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="WTSDS instance file")
    parser.add_argument("output", type=Path, help="output CSV file")
    args = parser.parse_args()
    try:
        if args.output.resolve() == args.instance.resolve() or (
            args.output.exists() and args.output.samefile(args.instance)
        ):
            raise ValueError("CSV output must be different from the instance file")
        instance = load_instance(args.instance)
        sequence = sorted(range(instance.job_count), key=lambda job: (instance.due_dates[job], job))
        result = evaluate_sequence(instance, sequence)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(JobEvaluation)])
            writer.writeheader()
            writer.writerows(asdict(job) for job in result.jobs)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Total weighted tardiness: {result.total_weighted_tardiness}")
    print(f"Total setup time: {result.total_setup_time}")
    print(f"Makespan: {result.makespan}")
    print(f"Tardy jobs: {result.tardy_job_count}")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
