"""Deterministic dispatch rules for single-machine WTSDS instances."""

from math import isfinite, log

from .simulator import operation_times, setup_times_from


DEFAULT_K1 = 2.0
DEFAULT_K2 = 2.0


def edd(instance):
    """Order by earliest due date, then job ID."""
    return sorted(range(instance.job_count), key=lambda job: (instance.due_dates[job], job))


def spt(instance):
    """Order by shortest processing time, then job ID."""
    return sorted(range(instance.job_count), key=lambda job: (instance.processing_times[job], job))


def minimum_setup(instance):
    """Select the shortest outgoing setup at each step."""
    remaining = set(range(instance.job_count))
    sequence = []
    previous = -1
    while remaining:
        setups = setup_times_from(instance, previous)
        previous = min(remaining, key=lambda job: (setups[job], job))
        sequence.append(previous)
        remaining.remove(previous)
    return sequence


def atcs(instance, k1=DEFAULT_K1, k2=DEFAULT_K2):
    """Select the largest ATCS score at each step."""
    for name, value in (("k1", k1), ("k2", k2)):
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")

    remaining = set(range(instance.job_count))
    sequence = []
    previous = -1
    completion = 0
    processing = instance.processing_times
    while remaining:
        setups = setup_times_from(instance, previous)
        mean_p = sum(processing[job] for job in remaining) / len(remaining)
        mean_setup = sum(setups[job] for job in remaining) / len(remaining)

        def priority(job):
            weight = instance.weights[job]
            if weight == 0:
                return (0, 0, -job)
            duration = processing[job]
            slack = max(instance.due_dates[job] - duration - completion, 0)
            slack_penalty = (slack / mean_p) / k1 if mean_p else 0
            setup_penalty = (setups[job] / mean_setup) / k2 if mean_setup else 0
            # Comparing log scores avoids underflow for small positive scores.
            # A positive-weight, zero-duration job gets priority over positive durations.
            log_rate = log(weight / duration) if duration else log(weight)
            score = log_rate - slack_penalty - setup_penalty
            return (1 if duration else 2, score, -job)

        job = max(remaining, key=priority)
        sequence.append(job)
        remaining.remove(job)
        _, completion = operation_times(completion, setups[job], processing[job])
        previous = job
    return sequence
