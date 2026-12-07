"""Train one CPU WTSDS DQN and select its checkpoint on validation cost."""

import argparse
import csv
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dqn_common import MODES, RESULTS, load_split, result_row, reward_scale, rollout, write_json
from scripts.evaluate_static import write_csv
from src.scheduling_env import SchedulingEnv


def train(args, output, torch, dqn):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seen = set()
    training = load_split("train", seen)
    validation = load_split("validation", seen)
    config = replace(dqn.DQNConfig(), warmup_steps=args.warmup_steps)
    K = reward_scale(training)
    metadata = {
        "mode": args.mode, "seed": args.seed, "K": K, "device": "cpu",
        "torch_version": str(torch.__version__), "cpu_threads": 1,
        "hyperparameters": asdict(config), "requested_episodes": args.episodes,
        "validation_interval": 200, "validation_epsilon": 0.0,
        "validation_used_for_checkpoint_selection": True,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", metadata)
    agent = dqn.Agent(config, args.seed)
    order = Random(args.seed)
    indices = list(range(len(training)))
    env = SchedulingEnv(args.mode, K=K)
    best_cost = float("inf")
    initial = [parameter.detach().clone() for parameter in agent.online.parameters()]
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
                outcomes = [rollout(item, args.mode, K, choose) for item in validation]
                cost = mean(result.total_weighted_tardiness for _, result in outcomes)
                checkpoint = {
                    **metadata, "episodes": episode, "steps": agent.steps,
                    "updates": agent.updates, "validation_mean_cost": cost,
                    "max_loss": agent.max_loss,
                    "parameters_changed": any(
                        not torch.equal(old, new)
                        for old, new in zip(initial, agent.online.parameters())
                    ),
                    "model": agent.online.state_dict(),
                }
                path = output / f"episode_{episode:04d}.pt"
                torch.save(checkpoint, path)
                restored, _ = dqn.load_checkpoint(path)
                restored_choose = partial(dqn.greedy_action, restored)
                for sample, expected in zip(validation, outcomes):
                    if rollout(sample, args.mode, K, restored_choose) != expected:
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
                print(f"{args.mode} seed={args.seed} episode={episode} K={K} cost={cost}", flush=True)
            writer.writerow((args.mode, args.seed, episode, item.instance_id, agent.steps,
                             agent.updates, K, agent.epsilon, episode_reward, cost, selected))
            stream.flush()
    if not agent.updates or not checkpoint["parameters_changed"]:
        print("No parameter update verified. Increase episodes or reduce --warmup-steps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--output", type=Path, help="New directory for this run")
    args = parser.parse_args()
    if args.episodes < 1 or args.warmup_steps < 1 or not 0 <= args.seed < 2**63:
        parser.error("episodes and warmup must be positive and seed must be in [0, 2**63)")
    try:
        import torch
        from src import dqn
    except (ImportError, OSError) as error:
        parser.exit(1, f"CPU PyTorch unavailable: {error}\n")
    output = args.output or RESULTS / f"{args.mode}_{args.seed}"
    train(args, output, torch, dqn)


if __name__ == "__main__":
    main()
