"""Train one CPU/CUDA WTSDS DQN and select its checkpoint on validation cost."""

import argparse
import csv
from dataclasses import asdict, replace
from functools import partial
from math import isfinite
import os
from pathlib import Path
from random import Random
from statistics import mean
import sys
from time import perf_counter

# Must be set before CUDA/cuBLAS initialization for deterministic CUDA operations.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dqn_common import MODES, RESULTS, load_split, result_row, reward_scale, rollout, write_json
from scripts.evaluate_static import write_csv
from src.scheduling_env import SchedulingEnv, observation_size


def train(args, output, torch, dqn):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = dqn.resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    seen = set()
    training = load_split("train", seen)
    validation = load_split("validation", seen)
    config = replace(dqn.DQNConfig(), warmup_steps=args.warmup_steps,
                     learning_rate=getattr(args, "learning_rate", 0.001))
    observation = getattr(args, "observation", "summary")
    algorithm = getattr(args, "algorithm", "dqn")
    K = reward_scale(training)
    metadata = {
        "mode": args.mode, "seed": args.seed, "K": K, "device": str(device),
        "torch_version": str(torch.__version__), "cpu_threads": 1,
        "cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "hyperparameters": asdict(config), "requested_episodes": args.episodes,
        "validation_interval": 200, "validation_epsilon": 0.0,
        "validation_used_for_checkpoint_selection": True,
        "observation": observation, "observation_size": observation_size(observation),
        "algorithm": algorithm,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", metadata)
    agent = dqn.Agent(config, args.seed, device, observation=observation, algorithm=algorithm)
    order = Random(args.seed)
    indices = list(range(len(training)))
    env = SchedulingEnv(args.mode, K=K, observation=observation)
    best_cost = float("inf")
    initial = [parameter.detach().clone() for parameter in agent.online.parameters()]
    started = perf_counter()
    print(f"Training {args.mode} seed={args.seed} device={device} observation={observation} "
          f"algorithm={algorithm} lr={config.learning_rate} "
          f"episodes={args.episodes}", flush=True)
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "seed", "episode", "instance_id", "steps", "updates",
                         "K", "epsilon", "episode_reward", "validation_mean_cost", "selected"))
        for episode in range(1, args.episodes + 1):
            offset = (episode - 1) % len(indices)
            if offset == 0:
                order.shuffle(indices)
            item = training[indices[offset]]
            state = env.reset(item)
            done = False
            episode_reward = 0.0
            while not done:
                action = agent.action(state)
                next_state, reward, done, _ = env.step(action)
                agent.observe(state, action, reward, next_state, done)
                state = next_state
                episode_reward += reward
            cost, selected = "", False
            if episode % 200 == 0 or episode == args.episodes:
                choose = partial(dqn.greedy_action, agent.online)
                outcomes = [rollout(item, args.mode, K, choose, observation=observation) for item in validation]
                cost = mean(result.total_weighted_tardiness for _, result in outcomes)
                checkpoint = {
                    **metadata, "episodes": episode, "steps": agent.steps,
                    "updates": agent.updates, "validation_mean_cost": cost,
                    "max_loss": agent.max_loss,
                    "parameters_changed": any(
                        not torch.equal(old, new)
                        for old, new in zip(initial, agent.online.parameters())
                    ),
                    "model": {key: value.detach().cpu() for key, value in agent.online.state_dict().items()},
                }
                path = output / f"episode_{episode:04d}.pt"
                torch.save(checkpoint, path)
                restored, _ = dqn.load_checkpoint(path, device)
                restored_choose = partial(dqn.greedy_action, restored)
                for sample, expected in zip(validation, outcomes):
                    if rollout(sample, args.mode, K, restored_choose, observation=observation) != expected:
                        raise RuntimeError("Reloaded checkpoint changed actions or evaluation")
                write_csv(output / f"validation_{episode:04d}.csv", [
                    result_row(sample, args.mode, "dqn", args.seed, 1, result)
                    for sample, (_, result) in zip(validation, outcomes)
                ])
                selected = cost < best_cost
                if selected:
                    best_cost = cost
                    write_json(output / "selected.json", {
                        **{key: value for key, value in checkpoint.items() if key != "model"},
                        "checkpoint": path.name,
                    })
                print(f"{args.mode} seed={args.seed} episode={episode} K={K} "
                      f"validation_cost={cost:.2f} best={best_cost:.2f}", flush=True)
            writer.writerow((args.mode, args.seed, episode, item.instance_id, agent.steps,
                             agent.updates, K, agent.epsilon, episode_reward, cost, selected))
            stream.flush()
            if episode % args.log_interval == 0 or episode == args.episodes:
                print(f"episode={episode}/{args.episodes} steps={agent.steps} "
                      f"epsilon={agent.epsilon:.4f} elapsed_s={perf_counter() - started:.1f}", flush=True)
    if not agent.updates or not checkpoint["parameters_changed"]:
        print("No parameter update verified. Increase episodes or reduce --warmup-steps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:<visible index>; no CPU fallback")
    parser.add_argument("--observation", choices=("summary", "recommended"), default="summary",
                        help="Original 8 features or 28 features including each action's recommended job")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--algorithm", choices=("dqn", "double_dqn"), default="dqn")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    args = parser.parse_args()
    if min(args.episodes, args.warmup_steps, args.log_interval) < 1 or not 0 <= args.seed < 2**63:
        parser.error("episodes, warmup and log interval must be positive; seed must be in [0, 2**63)")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    try:
        import torch
        from src import dqn
    except (ImportError, OSError) as error:
        parser.exit(1, f"PyTorch unavailable: {error}\n")
    output = args.output or RESULTS / f"{args.mode}_{args.seed}"
    try:
        train(args, output, torch, dqn)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot train: {error}\n")


if __name__ == "__main__":
    main()
