"""Evaluate complete single-machine schedules without idle time."""

from dataclasses import dataclass


@dataclass(frozen=True)
class JobEvaluation:
    position: int
    job_id: int
    previous_job_id: int
    processing_time: int
    weight: int
    due_date: int
    setup_time: int
    start_time: int
    completion_time: int
    tardiness: int
    weighted_tardiness: int


@dataclass(frozen=True)
class ScheduleEvaluation:
    jobs: tuple[JobEvaluation, ...]
    total_weighted_tardiness: int
    total_setup_time: int
    makespan: int
    tardy_job_count: int


def setup_times_from(instance, previous_job):
    """Return setup times indexed by the next job ID."""
    return instance.initial_setup if previous_job == -1 else instance.setup[previous_job]


def operation_times(previous_completion, setup_time, processing_time):
    """Return processing start and completion after applying the setup."""
    start = previous_completion + setup_time
    return start, start + processing_time


def evaluate_sequence(instance, sequence):
    """Apply each setup and process the next job as soon as the setup ends."""
    sequence = tuple(sequence)
    if (
        len(sequence) != instance.job_count
        or any(type(job) is not int for job in sequence)
        or set(sequence) != set(range(instance.job_count))
    ):
        raise ValueError("Sequence must contain each zero-based job ID exactly once")

    jobs = []
    completion_time = 0
    previous = -1
    for position, job in enumerate(sequence, start=1):
        setup = setup_times_from(instance, previous)[job]
        processing_time = instance.processing_times[job]
        weight = instance.weights[job]
        due_date = instance.due_dates[job]
        start_time, completion_time = operation_times(completion_time, setup, processing_time)
        tardiness = max(0, completion_time - due_date)
        jobs.append(JobEvaluation(
            position=position,
            job_id=job,
            previous_job_id=previous,
            processing_time=processing_time,
            weight=weight,
            due_date=due_date,
            setup_time=setup,
            start_time=start_time,
            completion_time=completion_time,
            tardiness=tardiness,
            weighted_tardiness=weight * tardiness,
        ))
        previous = job

    return ScheduleEvaluation(
        jobs=tuple(jobs),
        total_weighted_tardiness=sum(job.weighted_tardiness for job in jobs),
        total_setup_time=sum(job.setup_time for job in jobs),
        makespan=completion_time,
        tardy_job_count=sum(job.tardiness > 0 for job in jobs),
    )
