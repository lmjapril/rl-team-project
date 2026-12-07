"""Compare selected WTSDS checkpoints and weighted baselines on validation."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from functools import partial
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dqn_common import MODES, RESULTS, STATIC, load_split, result_row, rollout, write_json
from scripts.evaluate_static import write_csv
from src.simulator import evaluate_sequence
from src.static_rules import WEIGHTS, static_sequence


def load_policies(args):
    if args.baselines_only:
        return {}
    import torch
    from src.dqn import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    policies = {}
    scales = set()
    for mode in MODES:
        policies[mode] = {}
        for path in getattr(args, mode):
            if path.is_dir():
                selection = json.loads((path / "selected.json").read_text(encoding="utf-8"))
                path = path / selection["checkpoint"]
            model, checkpoint = load_checkpoint(path)
            seed = checkpoint["seed"]
            if checkpoint["mode"] != mode or seed in policies[mode]:
                raise ValueError(f"{path}: expected mode {mode} and a unique seed")
            K = checkpoint["K"]
            scales.add(K)
            policies[mode][seed] = (partial(greedy_action, model), K, path, checkpoint["episodes"])
    if policies["current"].keys() != policies["urgent"].keys() or len(scales) != 1:
        raise ValueError("Current and urgent checkpoints must have matching seeds and a common K")
    return policies


def summarize(costs):
    per_instance = {
        method: {key: Fraction(sum(values), len(values)) for key, values in items.items()}
        for method, items in costs.items()
    }
    means = {method: float(mean(items.values())) for method, items in per_instance.items()}
    pairs = [(f"dqn_{mode}", f"static_{mode}") for mode in MODES]
    pairs += [("dqn_urgent", "dqn_current")]
    pairs += [(f"dqn_{mode}", f"random_weighted_{mode}") for mode in MODES]
    comparisons = []
    for left, right in pairs:
        if left not in per_instance or right not in per_instance:
            continue
        deltas = [cost - per_instance[right][key] for key, cost in per_instance[left].items()]
        comparisons.append({
            "left": left, "right": right, "mean_cost_difference": float(mean(deltas)),
            "wins": sum(delta < 0 for delta in deltas), "ties": deltas.count(0),
            "losses": sum(delta > 0 for delta in deltas),
        })
    return means, comparisons


def read_baselines(path, instances, seeds):
    """Read matching baseline rows from a prior evaluation on this split."""
    conditions = {
        str(item.instance_id): (str(item.tau), str(item.r), str(item.eta))
        for item in instances
    }
    settings = [("static", "", "1")]
    settings.extend(("random_weighted", str(seed), str(i)) for i, seed in enumerate(seeds, 1))
    expected = {
        (mode, instance_id, policy, seed, repetition)
        for mode in MODES
        for instance_id in conditions
        for policy, seed, repetition in settings
    }
    by_instance = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] == "dqn":
                continue
            mode, instance_id = row["mode"], row["instance_id"]
            key = (mode, instance_id, row["policy"], row["seed"], row["repetition"])
            if key not in expected or conditions[instance_id] != (row["tau"], row["r"], row["eta"]):
                raise ValueError(f"{path}: unexpected baseline row {key}")
            expected.remove(key)
            row.setdefault("job_sequence", "")
            by_instance[mode, instance_id].append(row)
    if expected:
        raise ValueError(f"{path}: missing {len(expected)} baseline rows")
    return by_instance


def evaluate(args, policies):
    instances = load_split("validation")
    rows = []
    costs = defaultdict(lambda: defaultdict(list))
    seeds = [args.random_seed + index for index in range(args.random_repeats)]
    cached = read_baselines(args.baseline_details, instances, seeds) if args.baseline_details else None

    def record(row):
        rows.append(row)
        method = f'{row["policy"]}_{row["mode"]}'
        costs[method][int(row["instance_id"])].append(int(row["total_weighted_tardiness"]))

    for mode in MODES:
        generators = [Random(seed) for seed in seeds]
        for item in instances:
            if cached is None:
                result = evaluate_sequence(item, static_sequence(item, *STATIC[mode]))
                record(result_row(item, mode, "static", "", 1, result))
                for repetition, (seed, rng) in enumerate(zip(seeds, generators), 1):
                    _, result = rollout(item, mode, 1, lambda _: rng.randrange(len(WEIGHTS)))
                    record(result_row(item, mode, "random_weighted", seed, repetition, result))
            else:
                for row in cached[mode, str(item.instance_id)]:
                    record(row)
            for seed, (choose, K, _, _) in sorted(policies.get(mode, {}).items()):
                _, result = rollout(item, mode, K, choose)
                record(result_row(item, mode, "dqn", seed, 1, result))
    means, comparisons = summarize(costs)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_details.csv", rows)
    write_json(output / "validation_summary.json", {
        "instance_count": len(instances),
        "validation_used_for_checkpoint_selection": bool(policies),
        "note": "Training selects checkpoints on this validation split. Official final evaluation is separate.",
        "baselines_only": args.baselines_only,
        "random_repeats_per_instance": args.random_repeats,
        "random_seeds": seeds,
        "baseline_details_source": str(args.baseline_details) if args.baseline_details else None,
        "static_weight_ids": {mode: weight_id for mode, (_, weight_id) in STATIC.items()},
        "checkpoints": [
            {"mode": mode, "seed": seed, "K": K, "path": str(path), "episodes": episodes}
            for mode, entries in policies.items()
            for seed, (_, K, path, episodes) in sorted(entries.items())
        ],
        "aggregation": "Average repetitions or training seeds within each instance before pairing.",
        "mean_costs": means,
        "paired_comparisons": comparisons,
    })
    print(f"{len(rows)} validation rows in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument(f"--{mode}", type=Path, action="append",
                            help="Checkpoint or run directory. Repeat for multiple seeds.")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--baseline-details", type=Path,
                        help="Reuse a verified baseline CSV for the same data and settings")
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--random-seed", type=int, default=91000)
    parser.add_argument("--output", type=Path, default=RESULTS / "comparison")
    args = parser.parse_args()
    if args.random_repeats < 2:
        parser.error("Use at least two random repetitions")
    if args.baselines_only and (args.current or args.urgent):
        parser.error("--baselines-only cannot be combined with checkpoints")
    if not args.baselines_only and not (args.current and args.urgent):
        parser.error("Supply both --current and --urgent, or use --baselines-only")
    try:
        policies = load_policies(args)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot load CPU policies: {error}\n")
    try:
        evaluate(args, policies)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot evaluate policies: {error}\n")


if __name__ == "__main__":
    main()
