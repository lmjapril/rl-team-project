"""Recorded dispatch decisions and exact conditional suffix explanations."""

from dataclasses import asdict

from .exact_suffix import MAX_SUFFIX_JOBS, solve_suffix
from .scheduling_env import OBSERVATION_FEATURES, SUMMARY_FEATURES, SchedulingEnv
from .simulator import evaluate_sequence
from .static_rules import WEIGHTS, candidate_features, job_rates, select_candidate

OBSERVATIONS = SUMMARY_FEATURES


def recommendations(instance, remaining, previous, time):
    features = candidate_features(instance, remaining, previous, time, job_rates(instance))
    return {
        action: remaining[select_candidate(instance, remaining, features, "Static Current", action)]
        for action in range(len(WEIGHTS))
    }


def trace_policy(instance, choose):
    """choose(observation) returns (weight ID, Q values or an empty tuple)."""
    schema = getattr(choose, "observation", "summary")
    env = SchedulingEnv("current", K=1, observation=schema)
    observation = env.reset(instance)
    time, previous, remaining = 0, -1, list(range(instance.job_count))
    decisions = []
    for step in range(1, instance.job_count + 1):
        menu = recommendations(instance, remaining, previous, time)
        action, qvalues = choose(observation)
        record = {
            "step": step, "current_time": time, "previous_job_id": previous,
            **dict(zip(OBSERVATION_FEATURES[schema], observation)), "weight_id": action,
            **dict(zip(("urgency_weight", "setup_weight", "importance_weight"), WEIGHTS[action])),
            **{f"action_{key}_job": job for key, job in menu.items()},
            **{f"q_{key}": qvalues[key] if qvalues else None for key in menu},
            "unique_recommended_jobs": len(set(menu.values())),
        }
        observation, _, _, info = env.step(action)
        if info["job_id"] != menu[action]:
            raise RuntimeError("Recorded recommendation disagrees with environment")
        record.update(info)
        decisions.append(record)
        previous, time = info["job_id"], info["completion_time"]
        remaining.remove(previous)
    result = evaluate_sequence(instance, env.sequence)
    if sum(row["weighted_tardiness"] for row in decisions) != result.total_weighted_tardiness:
        raise RuntimeError("Trace costs disagree with schedule evaluator")
    return result, decisions


def common_suffix(instance, policies, remaining_count=MAX_SUFFIX_JOBS):
    """Analyze one decision on the same Static Current prefix for all policies."""
    count = min(remaining_count, instance.job_count)
    if not 1 <= count <= MAX_SUFFIX_JOBS:
        raise ValueError("Suffix size must be between 1 and 7")
    env = SchedulingEnv("current", K=1)
    observation = env.reset(instance)
    time, previous = 0, -1
    for _ in range(instance.job_count - count):
        observation, _, _, info = env.step(2)
        time, previous = info["completion_time"], info["job_id"]
    remaining = sorted(set(range(instance.job_count)).difference(env.sequence))
    menu = recommendations(instance, remaining, previous, time)
    exact = solve_suffix(instance, time, previous, remaining)
    menu_cost = min(exact.by_first_job[job].cost for job in set(menu.values()))
    features = candidate_features(instance, remaining, previous, time, job_rates(instance))
    jobs = []
    for offset, job in enumerate(remaining):
        forced = exact.by_first_job[job]
        jobs.append({
            "job_id": job, "processing_time": instance.processing_times[job],
            "weight": instance.weights[job], "due_date": instance.due_dates[job],
            "immediate_setup": features[0][offset], "slack_if_next": features[2][offset],
            "in_menu": job in menu.values(), "optimal_first": job in exact.optimal_first_jobs,
            "forced_suffix_cost": forced.cost, "first_decision_loss": forced.cost - exact.best.cost,
            "optimal_suffix_after_forcing": " ".join(map(str, forced.sequence)),
        })
    choices = []
    observations = {"summary": observation}
    for name, choose in policies.items():
        schema = getattr(choose, "observation", "summary")
        if schema not in observations:
            other = SchedulingEnv("current", K=1, observation=schema)
            other_observation = other.reset(instance)
            for _ in env.sequence:
                other_observation, _, _, _ = other.step(2)
            if other.sequence != env.sequence:
                raise RuntimeError("Observation schemas changed the common prefix")
            observations[schema] = other_observation
        action, _ = choose(observations[schema])
        chosen = menu[action]
        chosen_cost = exact.by_first_job[chosen].cost
        choices.append({
            "policy": name, "weight_id": action, "job_id": chosen,
            "C_all": exact.best.cost, "C_menu": menu_cost, "C_chosen": chosen_cost,
            "menu_loss": menu_cost - exact.best.cost, "selection_loss": chosen_cost - menu_cost,
            "total_loss": chosen_cost - exact.best.cost,
        })
    state = {
        "prefix_policy": "Static Current ID 2", "prefix_sequence": list(env.sequence),
        "prefix_length": len(env.sequence), "current_time": time, "previous_job_id": previous,
        "remaining_jobs": remaining, "recommendations": menu,
        "observation_schemas": {name: getattr(choose, "observation", "summary") for name, choose in policies.items()},
        "optimal_first_jobs": list(exact.optimal_first_jobs),
        "scope": "One first decision; all subsequent remaining jobs are optimized exactly. Prefix is fixed.",
    }
    return state, jobs, choices


def ranked_cases(costs, reference, target):
    """Choose low, middle and high signed cost differences, with stable ID ties."""
    ordered = sorted(costs, key=lambda row: (row[target] - row[reference], row["instance_id"]))
    if not ordered:
        raise ValueError("No cases available")
    selected, used = [], set()
    for label, offset in (("low_delta", 0), ("middle_delta", (len(ordered) - 1) // 2),
                          ("high_delta", len(ordered) - 1)):
        row = ordered[offset]
        if row["instance_id"] not in used:
            selected.append((label, row["instance_id"]))
            used.add(row["instance_id"])
    return ordered, selected


def schedule_rows(result):
    return [asdict(job) for job in result.jobs]
