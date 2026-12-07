"""Fixed-weight dispatch rules with optional outgoing setup lookahead."""

from math import inf

from .simulator import operation_times, setup_times_from


WEIGHTS = (
    (0.34, 0.33, 0.33),
    (0.65, 0.15, 0.20),
    (0.15, 0.65, 0.20),
    (0.15, 0.20, 0.65),
    (0.45, 0.45, 0.10),
)
METHODS = ("Static Current", "Static All", "Static Urgent")
RHO = 0.5
URGENT_LIMIT = 3


def minmax(values):
    low, high = min(values), max(values)
    if low == high:
        return [0.0] * len(values)
    if high == inf:
        return [float(value == inf) for value in values]
    return [(value - low) / (high - low) for value in values]


def next_setup_means(instance, candidates, slacks, method):
    """Return outgoing means aligned with candidates, excluding self transitions."""
    if method == "Static Urgent":
        ranked = sorted(zip(slacks, candidates))
        targets = [job for _, job in ranked[:URGENT_LIMIT + 1]]
        count = min(URGENT_LIMIT, len(candidates) - 1)
    else:
        targets = candidates
        count = len(candidates) - 1
    if not count:
        return [0.0] * len(candidates)
    means = []
    for job in candidates:
        row = setup_times_from(instance, job)
        followers = [other for other in targets if other != job][:count]
        means.append(sum(row[other] for other in followers) / count)
    return means


def static_sequence(instance, method, weight_id, *, rho=RHO):
    """Select jobs using one fixed weight vector for the entire schedule."""
    if method not in METHODS:
        raise ValueError(f"Unknown static rule: {method}")
    if type(weight_id) is not int or not 0 <= weight_id < len(WEIGHTS):
        raise ValueError(f"Weight ID must be between 0 and {len(WEIGHTS) - 1}")
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    a, b, c = WEIGHTS[weight_id]
    processing = instance.processing_times
    rates = [
        weight / duration if duration else (inf if weight else 0.0)
        for weight, duration in zip(instance.weights, processing)
    ]
    remaining = list(range(instance.job_count))
    sequence = []
    previous, time = -1, 0
    while len(remaining) > 1:
        setups = setup_times_from(instance, previous)
        immediate = [setups[job] for job in remaining]
        completions = [
            operation_times(time, setup, processing[job])[1]
            for job, setup in zip(remaining, immediate)
        ]
        slacks = [instance.due_dates[job] - end for job, end in zip(remaining, completions)]
        urgency = minmax([-slack for slack in slacks])
        setup_scores = [1 - value for value in minmax(immediate)]
        weight_scores = minmax([rates[job] for job in remaining])
        if method != "Static Current" and rho:
            future = minmax(next_setup_means(instance, remaining, slacks, method))
            setup_scores = [
                (1 - rho) * current + rho * (1 - after)
                for current, after in zip(setup_scores, future)
            ]
        scores = [a * u + b * q + c * v for u, q, v in zip(urgency, setup_scores, weight_scores)]
        # Remaining jobs stay in ID order; max picks the first equal score.
        choice = max(range(len(remaining)), key=scores.__getitem__)
        time = completions[choice]
        previous = remaining.pop(choice)
        sequence.append(previous)
    return sequence + remaining
