"""Generate and verify the WTSDS training split."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

if __package__:
    from . import generate_validation as generator
else:
    import generate_validation as generator

from src.wtsds import load_instance


TRAIN = generator.ROOT / "data" / "train" / "wtsds"
DEFAULT_SEED = 20261208
PER_CONDITION = 100


def check_split(paths, split, per_condition, seen):
    counts = Counter()
    for path in sorted(paths):
        item = load_instance(path)
        if item.job_count != generator.JOB_COUNT:
            raise ValueError(f"{path}: expected {generator.JOB_COUNT} jobs")
        counts[item.tau, item.r, item.eta] += 1
        content = generator.instance_content(item)
        if content in seen:
            raise ValueError(f"{path}: duplicate job and setup data from {seen[content]}")
        seen[content] = path
    expected = {condition: per_condition for condition in generator.CONDITIONS}
    if counts != expected:
        raise ValueError(f"{split}: expected {per_condition} instances per condition, found {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        seen = dict.fromkeys(generator.official_contents(), "official originals")
        check_split(
            generator.VALIDATION.glob("*.instance"), "validation", generator.PER_CONDITION, seen
        )
        if args.verify_only:
            counts = check_split(TRAIN.glob("*.instance"), "training", PER_CONDITION, seen)
        else:
            rng = Random(args.seed)
            conditions = (condition for condition in generator.CONDITIONS for _ in range(PER_CONDITION))
            TRAIN.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=TRAIN.parent) as directory:
                staging = Path(directory)
                for number, condition in enumerate(conditions, start=1):
                    item = generator.generate(rng, number, *condition)
                    generator.write_instance(
                        staging / f"train_{number:04}.instance", item, args.seed,
                        seed_label="Training Seed",
                    )
                paths = sorted(staging.glob("*.instance"))
                counts = check_split(paths, "training", PER_CONDITION, seen)
                unexpected = {path.name for path in TRAIN.glob("*.instance")} - {
                    path.name for path in paths
                }
                if unexpected:
                    raise ValueError(f"Unexpected training filenames: {sorted(unexpected)}")
                TRAIN.mkdir(exist_ok=True)
                for path in paths:
                    path.replace(TRAIN / path.name)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    if not args.verify_only:
        print(f"Generated training data in {TRAIN} (seed={args.seed})")
    for (tau, r, eta), count in sorted(counts.items()):
        print(f"Tau={tau}, R={r}, Eta={eta}: {count}")
    print(f"Verified {sum(counts.values())} training instances, {generator.JOB_COUNT} jobs each.")
    print("No duplicate job and setup data within training or against validation and official originals.")


if __name__ == "__main__":
    main()
