"""Generate a reproducible WTSDS validation set using Cicirello's published procedure."""

import argparse
import sys
from decimal import Decimal
from itertools import product
from math import ceil, floor
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.wtsds import WTSDSInstance, load_instance


RAW = ROOT / "data" / "raw" / "wtsds"
VALIDATION = ROOT / "data" / "validation" / "wtsds"
DEFAULT_SEED = 20261207
JOB_COUNT = 60
PER_CONDITION = 20
CONDITIONS = tuple(product(
    map(Decimal, ("0.3", "0.6", "0.9")),
    map(Decimal, ("0.25", "0.75")),
    map(Decimal, ("0.25", "0.75")),
))


def instance_content(instance):
    """Use job data and both kinds of setup times as the identity."""
    return (
        instance.processing_times, instance.weights, instance.due_dates,
        instance.initial_setup, instance.setup,
    )


def generate(rng, instance_id, tau, r, eta):
    mean_setup = int(100 * eta)
    # At n=60 the original headers give beta=0.3 for both setup levels.
    makespan = JOB_COUNT * (100 + Decimal("0.3") * mean_setup)
    mean_due = (1 - tau) * makespan
    early = (ceil(mean_due * (1 - r)), floor(mean_due))
    late = (ceil(mean_due), floor(mean_due + (makespan - mean_due) * r))
    jobs = range(JOB_COUNT)
    processing = tuple(rng.randint(50, 150) for _ in jobs)
    weights = tuple(rng.randint(0, 10) for _ in jobs)
    due = tuple(rng.randint(*(early if rng.random() < float(tau) else late)) for _ in jobs)
    initial = tuple(rng.randint(0, 2 * mean_setup) for _ in jobs)
    setup = tuple(
        tuple(0 if i == j else rng.randint(0, 2 * mean_setup) for j in jobs)
        for i in jobs
    )
    return WTSDSInstance(
        instance_id, JOB_COUNT, processing, weights, due, setup, initial, tau, r, eta
    )


def write_instance(path, instance, seed, *, seed_label="Validation Seed"):
    lines = [
        f"Problem Instance: {instance.instance_id}", f"Problem Size: {instance.job_count}",
        "Begin Generator Parameters", f"Tau: {instance.tau}", f"R: {instance.r}",
        f"Eta: {instance.eta}", f"{seed_label}: {seed}", "End Generator Parameters",
        "Begin Problem Specification",
    ]
    for section, values in (
        ("Process Times:", instance.processing_times),
        ("Weights:", instance.weights),
        ("Duedates:", instance.due_dates),
    ):
        lines.append(section)
        lines.extend(map(str, values))
    lines.append("Setup Times:")
    lines.extend(f"-1\t{job}\t{value}" for job, value in enumerate(instance.initial_setup))
    lines.extend(
        f"{previous}\t{job}\t{value}"
        for previous, row in enumerate(instance.setup)
        for job, value in enumerate(row)
        if previous != job
    )
    lines.append("End Problem Specification")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def official_contents():
    originals = [load_instance(path) for path in RAW.glob("*.instance")]
    if len(originals) != 120 or {item.instance_id for item in originals} != set(range(1, 121)):
        raise ValueError("Expected official instances 1–120 for overlap checking")
    if any(item.job_count != JOB_COUNT for item in originals):
        raise ValueError("Expected 60 jobs in every official instance")
    return {instance_content(item) for item in originals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        seen = official_contents()
        rng = Random(args.seed)
        instances = []
        for number, (tau, r, eta) in enumerate(
            (condition for condition in CONDITIONS for _ in range(PER_CONDITION)), start=1
        ):
            item = generate(rng, number, tau, r, eta)
            content = instance_content(item)
            if content in seen:
                raise ValueError(f"Duplicate job and setup data for validation instance {number}")
            seen.add(content)
            instances.append(item)
        VALIDATION.mkdir(parents=True, exist_ok=True)
        for item in instances:
            write_instance(VALIDATION / f"validation_{item.instance_id:03}.instance", item, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Generated {len(instances)} instances in {VALIDATION} (seed={args.seed})")
    print("No duplicate job and setup data within validation or against the 120 originals.")


if __name__ == "__main__":
    main()
