"""Compare Current DQN observations (8 vs 28 features) at a fixed training budget."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, reward_scale, write_json
from scripts.evaluate_learning_budget import select_budget
from scripts.run_current_6000 import command, configure_gpu, prepare_data, split_digest
from src.scheduling_env import OBSERVATION_FEATURES

CONFIG = ROOT / "configs" / "current_observation_3600.json"


def baseline_entries(source, config, digests, hyperparameters, hardware=None, gpu=4):
    """Freeze selections within 3,600 episodes, never the source run's later best."""
    from src.dqn import checkpoint_observation, load_checkpoint

    original = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
    if (original["dataset_digests"] != digests or original["hyperparameters"] != hyperparameters
            or original["config"]["mode"] != config["mode"]
            or original["config"]["validation_interval"] != config["validation_interval"]):
        raise ValueError("Baseline data, hyperparameters or validation protocol differ; use --fresh-baseline")
    original_hardware = original["hardware"]
    if original_hardware["physical_gpu_index"] != gpu:
        raise ValueError("Baseline used another physical GPU; use --fresh-baseline")
    if hardware is not None and any(original_hardware[key] != hardware[key]
                                    for key in ("gpu_uuid", "torch_version", "cuda_version", "device")):
        raise ValueError("Baseline GPU or PyTorch environment differs; use --fresh-baseline")
    entries = []
    for seed in config["seeds"]:
        folder = source / f"seed_{seed}"
        path, episode, cost = select_budget(folder, config["episodes"], config["validation_interval"])
        _, metadata = load_checkpoint(path)
        expected = {"mode": "current", "seed": seed, "episodes": episode,
                    "validation_mean_cost": cost, "hyperparameters": hyperparameters,
                    "validation_interval": config["validation_interval"], "validation_epsilon": 0.0,
                    "device": original_hardware["device"], "torch_version": original_hardware["torch_version"],
                    "cpu_threads": 1}
        if (any(metadata.get(key) != value for key, value in expected.items())
                or checkpoint_observation(metadata) != "summary"):
            raise ValueError(f"{path}: baseline checkpoint settings differ")
        entries.append({
            "variant": "summary", "seed": seed, "path": str(folder.resolve()),
            "budget": config["episodes"], "reused": True,
            "selected_episode": episode, "validation_mean_cost": cost,
            "checkpoint": path.name, "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            "K": metadata["K"],
        })
    return original, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-run", type=Path, help="Existing matching 8-feature experiment")
    parser.add_argument("--fresh-baseline", action="store_true", help="Train both variants from scratch")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--plan-only", action="store_true", help="Validate data and baseline, without CUDA or training")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    try:
        if (config["mode"] != "current" or config["variants"] != ["summary", "recommended"]
                or config["validation_interval"] != 200 or config["episodes"] < 200
                or config["episodes"] % 200 or len(set(config["seeds"])) != len(config["seeds"])
                or not config["seeds"] or any(not 0 <= seed < 2**63 for seed in config["seeds"])
                or min(config["warmup_steps"], config["log_interval"]) < 1):
            raise ValueError("Use Current, summary/recommended, distinct valid seeds and a positive budget divisible by 200")
        if args.prepare_only:
            prepare_data(config)
            return
        if args.check_only:
            configure_gpu(args.gpu)
            return
        output = (args.output or ROOT / "results" / "dqn" / f"current_observation_3600_gpu{args.gpu}").resolve()
        if output.exists():
            raise ValueError(f"{output} already exists; choose a new --output")
        if args.plan_only:
            seen = set()
            datasets = {split: load_split(split, seen) for split in ("raw", "validation", "train")}
            hardware = None
        else:
            hardware = configure_gpu(args.gpu)
            datasets = prepare_data(config)
        import torch
        from src.dqn import DQNConfig, network

        hyperparameters = asdict(replace(DQNConfig(), warmup_steps=config["warmup_steps"]))
        digests = {split: split_digest(split) for split in datasets}
        source = (args.baseline_run or ROOT / "results" / "dqn" / f"current_6000_gpu{args.gpu}").resolve()
        original, entries = None, []
        if not args.fresh_baseline:
            original, entries = baseline_entries(source, config, digests, hyperparameters, hardware, args.gpu)
            if original["hardware"]["torch_version"] != str(torch.__version__):
                raise ValueError("Current PyTorch differs from the baseline; use --fresh-baseline")
        for variant in config["variants"]:
            if variant == "summary" and not args.fresh_baseline:
                continue
            entries.extend({"variant": variant, "seed": seed, "budget": config["episodes"],
                            "path": str(output / variant / f"seed_{seed}"), "reused": False}
                           for seed in config["seeds"])
        plan = {"output": str(output), "gpu": args.gpu, "episodes": config["episodes"],
                "new_training_runs": sum(not entry["reused"] for entry in entries),
                "runs": entries}
        print(json.dumps(plan, indent=2), flush=True)
        if args.plan_only:
            return
        from scripts.evaluate_final_wtsds import tune_atcs

        K = reward_scale(datasets["train"])
        if any(entry.get("K", K) != K for entry in entries):
            raise ValueError("Baseline reward scale differs from the current training data")
        output.mkdir(parents=True)
        atcs_settings = original["atcs"] if original is not None else tune_atcs(datasets["validation"], output)
        write_json(output / "experiment.json", {
            "experiment_type": "observation_ablation", "config": config, "hardware": hardware,
            "hyperparameters": hyperparameters, "dataset_digests": digests, "atcs": atcs_settings,
            "K": K, "runs": entries, "selection_split": "validation",
            "official_evaluation_during_training": False,
            "observation_features": {name: list(names) for name, names in OBSERVATION_FEATURES.items()},
            "recommended_feature_scales": ["initial mean processing time", "initial maximum job weight",
                                            "initial total processing time", "initial mean processing time"],
            "parameter_counts": {name: sum(value.numel() for value in network(DQNConfig().hidden_size,
                                observation=name).parameters()) for name in config["variants"]},
            "note": "Hidden layers stay 64/64; a larger input increases first-layer parameter count.",
        })
        for entry in entries:
            if entry["reused"]:
                continue
            command(ROOT / "scripts" / "train_dqn.py", "--mode", config["mode"],
                    "--seed", entry["seed"], "--episodes", config["episodes"],
                    "--observation", entry["variant"], "--warmup-steps", config["warmup_steps"],
                    "--log-interval", config["log_interval"], "--device", "cuda:0", "--output", entry["path"])
        command(ROOT / "scripts" / "evaluate_observation.py", "--run", output)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Observation experiment stopped: {error}\n")


if __name__ == "__main__":
    main()
