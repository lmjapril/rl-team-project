"""Data loading and schedule evaluation shared by the DQN entry points."""

import json
from collections import Counter
from dataclasses import asdict
from math import fsum, isclose
from pathlib import Path
from statistics import median

from scripts.generate_validation import CONDITIONS, instance_content
from src.scheduling_env import SchedulingEnv
from src.simulator import evaluate_sequence
from src.static_rules import static_sequence
from src.wtsds import load_instance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "dqn"
MODES = ("current", "urgent")
STATIC = {"current": ("Static Current", 2), "urgent": ("Static Urgent", 0)}


def load_split(split, seen=None):
    per_condition = {"train": 100, "validation": 20, "raw": 10}[split]
    folder = ROOT / "data" / split / "wtsds"
    instances = [load_instance(path) for path in sorted(folder.glob("*.instance"))]
    if Counter((item.tau, item.r, item.eta) for item in instances) != dict.fromkeys(
        CONDITIONS, per_condition
    ):
        raise ValueError(f"{folder}: expected {per_condition} instances per condition")
    if any(item.job_count != 60 for item in instances):
        raise ValueError(f"{folder}: expected 60 jobs per instance")
    if len({item.instance_id for item in instances}) != len(instances):
        raise ValueError(f"{folder}: duplicate instance IDs")
    if seen is None:
        seen = set()
    for item in instances:
        content = instance_content(item)
        if content in seen:
            raise ValueError(f"{folder}: duplicate job and setup data")
        seen.add(content)
    return instances


def reward_scale(training):
    return max(1.0, median(
        evaluate_sequence(item, static_sequence(item, *STATIC["current"]))
        .total_weighted_tardiness / item.job_count
        for item in training
    ))


def rollout_sequence(instance, mode, K, choose, *, observation="summary"):
    env = SchedulingEnv(mode, K=K, observation=observation)
    observation = env.reset(instance)
    done = False
    actions, rewards = [], []
    while not done:
        action = choose(observation)
        observation, reward, done, _ = env.step(action)
        actions.append(action)
        rewards.append(reward)
    return tuple(actions), env.sequence, rewards


def rollout(instance, mode, K, choose, *, observation="summary"):
    actions, sequence, rewards = rollout_sequence(instance, mode, K, choose, observation=observation)
    result = evaluate_sequence(instance, sequence)
    if not isclose(fsum(rewards), -result.total_weighted_tardiness / K, abs_tol=1e-12):
        raise RuntimeError("Environment rewards disagree with the common evaluator")
    return actions, result


def result_row(item, mode, policy, seed, repetition, result):
    metrics = asdict(result)
    del metrics["jobs"]
    return {
        "instance_id": item.instance_id, "tau": item.tau, "r": item.r, "eta": item.eta,
        "mode": mode, "policy": policy, "seed": seed, "repetition": repetition,
        **metrics, "job_sequence": " ".join(str(job.job_id) for job in result.jobs),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
