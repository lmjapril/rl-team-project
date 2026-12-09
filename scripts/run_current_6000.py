"""Prepare and run the Current learning-budget experiment on one physical GPU."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, write_json

CONFIG = ROOT / "configs" / "current_6000.json"


def command(*arguments):
    argv = [sys.executable, "-u", *map(str, arguments)]
    print("Running: " + " ".join(argv), flush=True)
    subprocess.run(argv, cwd=ROOT, check=True)


def split_digest(split):
    digest = sha256()
    for path in sorted((ROOT / "data" / split / "wtsds").glob("*.instance")):
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(sha256(path.read_bytes()).hexdigest()))
    return digest.hexdigest()


def prepare_data(config):
    # Populate absent splits only; validate existing data rather than overwrite it.
    for split, script, seed in (
        ("raw", "download_wtsds.py", None),
        ("validation", "generate_validation.py", config["validation_seed"]),
        ("train", "generate_training.py", config["training_seed"]),
    ):
        folder = ROOT / "data" / split / "wtsds"
        if not any(folder.glob("*.instance")):
            arguments = [] if seed is None else ["--seed", seed]
            command(ROOT / "scripts" / script, *arguments)
    seen = set()
    datasets = {split: load_split(split, seen) for split in ("raw", "validation", "train")}
    print("Verified 120 official, 240 validation and 1,200 training instances; no overlaps.", flush=True)
    return datasets


def configure_gpu(index):
    # Resolve the nvidia-smi index to a UUID, avoiding CUDA's enumeration order.
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    devices = {}
    for line in result.stdout.splitlines():
        number, uuid, name = (part.strip() for part in line.split(",", 2))
        devices[int(number)] = (uuid, name)
    if index not in devices:
        raise ValueError(f"Physical GPU {index} not found; available indices: {sorted(devices)}")
    uuid, name = devices[index]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from src.dqn import resolve_device

    device = resolve_device("cuda:0")
    probe = torch.ones((2, 2), device=device)
    if (probe @ probe).sum().item() != 8:
        raise ValueError("CUDA matrix-operation check failed")
    hardware = {
        "physical_gpu_index": index, "gpu_uuid": uuid, "gpu_name": name,
        "device": str(device), "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }
    print(json.dumps(hardware, indent=2), flush=True)
    return hardware


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4, help="Physical index shown by nvidia-smi (default: 4)")
    parser.add_argument("--output", type=Path, help="New experiment directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true", help="Check CUDA without preparing data or training")
    group.add_argument("--prepare-only", action="store_true", help="Prepare/verify data without importing PyTorch or training")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    try:
        if args.prepare_only:
            prepare_data(config)
            return
        hardware = configure_gpu(args.gpu)
        if args.check_only:
            return
        output = (args.output or ROOT / "results" / "dqn" / f"current_6000_gpu{args.gpu}").resolve()
        if output.exists():
            raise ValueError(f"{output} already exists; choose a new --output to preserve previous results")
        datasets = prepare_data(config)
        from scripts.evaluate_final_wtsds import tune_atcs
        from src.dqn import DQNConfig
        from src.simulator import evaluate_sequence
        from src.static_rules import static_sequence

        output.mkdir(parents=True)
        atcs = tune_atcs(datasets["validation"], output)
        static_cost = mean(
            evaluate_sequence(item, static_sequence(item, "Static Current", 2)).total_weighted_tardiness
            for item in datasets["validation"]
        )
        write_json(output / "experiment.json", {
            "config": config, "hardware": hardware,
            "hyperparameters": asdict(DQNConfig()),
            "dataset_digests": {split: split_digest(split) for split in datasets},
            "atcs": atcs, "static_current_validation_mean_cost": static_cost,
            "selection_split": "validation", "official_evaluation_during_training": False,
            "note": "Compare budgets within this CUDA run; original Windows CPU results may differ.",
        })
        for seed in config["seeds"]:
            command(
                ROOT / "scripts" / "train_dqn.py", "--mode", config["mode"],
                "--seed", seed, "--episodes", config["episodes"],
                "--warmup-steps", config["warmup_steps"], "--device", "cuda:0",
                "--log-interval", config["log_interval"], "--output", output / f"seed_{seed}",
            )
        command(ROOT / "scripts" / "evaluate_learning_budget.py", "--run", output)
        print(f"Finished. Compare budgets in {output / 'comparison' / 'validation' / 'budget_summary.csv'}", flush=True)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Experiment stopped: {error}\n")


if __name__ == "__main__":
    main()
