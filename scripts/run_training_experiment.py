"""Run separate 28-feature learning-rate or Double DQN ablations on one GPU."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, reward_scale, write_json
from scripts.evaluate_observation import selected_runs
from scripts.run_current_6000 import command, configure_gpu, prepare_data, split_digest
from src.scheduling_env import OBSERVATION_FEATURES

CONFIGS = {"learning_rate": "current_low_lr_3600.json", "double_dqn": "current_double_dqn_3600.json"}


def settings(config):
    from src.dqn import DQNConfig

    if (config["mode"] != "current" or config["observation"] != "recommended"
            or config["baseline_algorithm"] != "dqn" or config["baseline_learning_rate"] != .001
            or config["validation_interval"] != 200 or config["episodes"] < 200 or config["episodes"] % 200
            or not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"])
            or any(not 0 <= seed < 2**63 for seed in config["seeds"])
            or min(config["warmup_steps"], config["log_interval"]) < 1):
        raise ValueError("Invalid Current 28-feature ablation configuration")
    rate = config["target_learning_rate"]
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Target learning rate must be finite and positive")
    if config["experiment"] == "learning_rate":
        if config["target_algorithm"] != "dqn" or rate >= config["baseline_learning_rate"]:
            raise ValueError("Learning-rate experiment changes only the learning rate, keeping DQN")
    elif config["experiment"] == "double_dqn":
        if config["target_algorithm"] != "double_dqn" or rate != config["baseline_learning_rate"]:
            raise ValueError("Double DQN experiment keeps the original learning rate")
    else:
        raise ValueError("Unknown training experiment")
    base = asdict(replace(DQNConfig(), learning_rate=config["baseline_learning_rate"], warmup_steps=config["warmup_steps"]))
    target = {**base, "learning_rate": rate}
    return base, target


def reuse_baseline(source, config, digests, base, hardware=None, gpu=4):
    from src.dqn import checkpoint_algorithm, checkpoint_observation, load_checkpoint

    original = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
    if (original.get("experiment_type") != "observation_ablation" or original["dataset_digests"] != digests
            or original["hyperparameters"] != base or original["config"]["mode"] != "current"
            or original["config"]["episodes"] < config["episodes"]):
        raise ValueError("Baseline must be the matching completed 28-feature DQN experiment; use --fresh-baseline if needed")
    original_hardware = original["hardware"]
    if original_hardware["physical_gpu_index"] != gpu or (hardware is not None and any(
            original_hardware[key] != hardware[key] for key in ("gpu_uuid", "device", "torch_version", "cuda_version"))):
        raise ValueError("Baseline hardware or PyTorch differs; use --fresh-baseline")
    view = {**original, "config": {**original["config"], "episodes": config["episodes"],
                                   "variants": ["recommended"], "seeds": config["seeds"]},
            "runs": [row for row in original["runs"] if row["variant"] == "recommended" and row["seed"] in config["seeds"]]}
    entries = []
    for selection in selected_runs(source, view):
        path = Path(selection["checkpoint_path"])
        _, metadata = load_checkpoint(path)
        if (checkpoint_algorithm(metadata) != "dqn" or checkpoint_observation(metadata) != "recommended"
                or metadata["seed"] != selection["seed"] or metadata["episodes"] != selection["selected_episode"]
                or metadata["validation_mean_cost"] != selection["validation_mean_cost"]
                or metadata["hyperparameters"] != base or metadata["cpu_threads"] != 1):
            raise ValueError("Baseline checkpoint differs from recorded selection")
        entries.append({
            "variant": "baseline", "seed": selection["seed"], "path": str(path.parent),
            "observation": "recommended", "algorithm": "dqn", "hyperparameters": base,
            "budget": config["episodes"], "reused": True, "checkpoint": path.name,
            "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            "selected_episode": selection["selected_episode"], "validation_mean_cost": selection["validation_mean_cost"],
            "K": selection["K"],
        })
    return original, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(CONFIGS))
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-run", type=Path, default=ROOT / "results/dqn/current_observation_3600_gpu4")
    parser.add_argument("--fresh-baseline", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan-only", action="store_true")
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs" / CONFIGS[args.experiment]).read_text(encoding="utf-8"))
    try:
        if args.prepare_only:
            prepare_data(config)
            return
        if args.check_only:
            configure_gpu(args.gpu)
            return
        base, target = settings(config)
        expected_target = "low_lr" if args.experiment == "learning_rate" else "double_dqn"
        if config["experiment"] != args.experiment or config["variants"] != ["baseline", expected_target]:
            raise ValueError("Experiment name and variants disagree")
        suffix = "low_lr" if args.experiment == "learning_rate" else "double_dqn"
        output = (args.output or ROOT / "results/dqn" / f"current_{suffix}_{config['episodes']}_gpu{args.gpu}").resolve()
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

        digests = {split: split_digest(split) for split in datasets}
        original, entries = None, []
        if not args.fresh_baseline:
            original, entries = reuse_baseline(args.baseline_run.resolve(), config, digests, base, hardware, args.gpu)
            if original["hardware"]["torch_version"] != str(torch.__version__):
                raise ValueError("PyTorch version differs from baseline; use --fresh-baseline")
        for variant in config["variants"]:
            if variant == "baseline" and not args.fresh_baseline:
                continue
            entries.extend({
                "variant": variant, "seed": seed, "path": str(output / variant / f"seed_{seed}"),
                "observation": "recommended", "algorithm": "dqn" if variant == "baseline" else config["target_algorithm"],
                "hyperparameters": base if variant == "baseline" else target, "budget": config["episodes"], "reused": False,
            } for seed in config["seeds"])
        print(json.dumps({"experiment": args.experiment, "output": str(output), "gpu": args.gpu,
                          "new_training_runs": sum(not row["reused"] for row in entries), "runs": entries}, indent=2), flush=True)
        if args.plan_only:
            return
        K = reward_scale(datasets["train"])
        if any(row.get("K", K) != K for row in entries):
            raise ValueError("Baseline reward scale differs")
        output.mkdir(parents=True)
        if original is not None:
            atcs = original["atcs"]
        else:
            from scripts.evaluate_final_wtsds import tune_atcs

            atcs = tune_atcs(datasets["validation"], output)
        target_label = (f"DQN\nlr={config['target_learning_rate']}" if args.experiment == "learning_rate"
                        else f"Double DQN\nlr={config['target_learning_rate']}")
        write_json(output / "experiment.json", {
            "experiment_type": "training_ablation", "config": config, "hardware": hardware,
            "hyperparameters": base, "dataset_digests": digests, "atcs": atcs, "K": K, "runs": entries,
            "variant_labels": {"baseline": "DQN\nlr=0.001", expected_target: target_label},
            "selection_split": "validation", "official_evaluation_during_training": False,
            "parameter_counts": dict.fromkeys(config["variants"],
                (28 + 1) * base["hidden_size"] + (base["hidden_size"] + 1) * base["hidden_size"]
                + (base["hidden_size"] + 1) * 5),
            "observation_features": {"recommended": list(OBSERVATION_FEATURES["recommended"])},
            "note": "Independent ablation vs the original 28-feature DQN; no automatic execution of the other experiment.",
        })
        for entry in entries:
            if entry["reused"]:
                continue
            command(ROOT / "scripts/train_dqn.py", "--mode", "current", "--observation", "recommended",
                    "--algorithm", entry["algorithm"], "--learning-rate", entry["hyperparameters"]["learning_rate"],
                    "--seed", entry["seed"], "--episodes", config["episodes"], "--warmup-steps", config["warmup_steps"],
                    "--log-interval", config["log_interval"], "--device", "cuda:0", "--output", entry["path"])
        command(ROOT / "scripts/evaluate_observation.py", "--run", output)
        if importlib.util.find_spec("matplotlib") is not None:
            command(ROOT / "scripts/analyze_observation.py", "--run", output)
        else:
            print("CSV results ready. Install requirements-report.txt and run analyze_observation.py for plots.", flush=True)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Training experiment stopped: {error}\n")


if __name__ == "__main__":
    main()
