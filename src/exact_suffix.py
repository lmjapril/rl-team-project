"""Exact weighted tardiness for a short suffix of a fixed schedule."""

from dataclasses import dataclass
from itertools import permutations

from .simulator import operation_times, setup_times_from


MAX_SUFFIX_JOBS = 7


@dataclass(frozen=True)
class SuffixOrder:
    cost: int
    sequence: tuple[int, ...]


@dataclass(frozen=True)
class SuffixResult:
    best: SuffixOrder
    by_first_job: dict[int, SuffixOrder]

    @property
    def optimal_first_jobs(self):
        return tuple(job for job, result in self.by_first_job.items()
                     if result.cost == self.best.cost)


def solve_suffix(instance, current_time, previous_job, remaining_jobs):
    """Find the best suffix overall and for every forced first job.

    Supports zero to MAX_SUFFIX_JOBS distinct jobs. Use previous_job=-1 for
    the initial state at time zero. Tied sequences use lexicographic job order.
    """
    jobs = tuple(remaining_jobs)
    if len(jobs) > MAX_SUFFIX_JOBS:
        raise ValueError(f"Exact suffix supports at most {MAX_SUFFIX_JOBS} jobs")
    if (any(type(job) is not int or not 0 <= job < instance.job_count for job in jobs)
            or len(set(jobs)) != len(jobs)):
        raise ValueError("Remaining jobs must be distinct zero-based job IDs")
    if (type(previous_job) is not int or not -1 <= previous_job < instance.job_count
            or previous_job in jobs):
        raise ValueError("Previous job must be -1 or a job ID outside the suffix")
    if (type(current_time) is not int or current_time < 0
            or (previous_job == -1 and current_time != 0)):
        raise ValueError("Current time must be nonnegative and zero in the initial state")
    if not jobs:
        return SuffixResult(SuffixOrder(0, ()), {})

    by_first_job = {}
    for sequence in permutations(sorted(jobs)):
        completion, previous = current_time, previous_job
        cost = 0
        for job in sequence:
            setup = setup_times_from(instance, previous)[job]
            _, completion = operation_times(completion, setup, instance.processing_times[job])
            cost += instance.weights[job] * max(0, completion - instance.due_dates[job])
            previous = job
        first = sequence[0]
        if first not in by_first_job or cost < by_first_job[first].cost:
            by_first_job[first] = SuffixOrder(cost, sequence)
    best = min(by_first_job.values(), key=lambda result: (result.cost, result.sequence))
    return SuffixResult(best, by_first_job)
