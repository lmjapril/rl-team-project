"""Evaluate EDD, SPT, Minimum Setup, and ATCS on one WTSDS instance."""

import argparse
import csv
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dispatch_rules import DEFAULT_K1, DEFAULT_K2, atcs, edd, minimum_setup, spt
from src.simulator import evaluate_sequence
from src.wtsds import load_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="WTSDS instance file")
    parser.add_argument("output", type=Path, help="summary CSV file")
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--k2", type=float, default=DEFAULT_K2)
    args = parser.parse_args()
    try:
        if args.output.resolve() == args.instance.resolve() or (
            args.output.exists() and args.instance.exists() and args.output.samefile(args.instance)
        ):
            raise ValueError("CSV output must be different from the instance file")
        instance = load_instance(args.instance)
        sequences = (
            ("EDD", edd(instance)),
            ("SPT", spt(instance)),
            ("Minimum Setup", minimum_setup(instance)),
            ("ATCS", atcs(instance, args.k1, args.k2)),
        )
        rows = []
        for algorithm, sequence in sequences:
            result = evaluate_sequence(instance, sequence)
            rows.append({
                "instance_id": instance.instance_id,
                "algorithm": algorithm,
                "total_weighted_tardiness": result.total_weighted_tardiness,
                "total_setup_time": result.total_setup_time,
                "makespan": result.makespan,
                "tardy_job_count": result.tardy_job_count,
                "k1": args.k1 if algorithm == "ATCS" else "",
                "k2": args.k2 if algorithm == "ATCS" else "",
            })
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"ATCS k1={args.k1}, k2={args.k2}")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
