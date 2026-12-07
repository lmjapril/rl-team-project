"""One-job-per-step WTSDS environment for discrete weight selection."""

from math import isfinite
from statistics import median

from .static_rules import candidate_features, job_rates, select_candidate, validate_weight_id


class SchedulingEnv:
    def __init__(self, mode, *, K):
        methods = {"current": "Static Current", "urgent": "Static Urgent"}
        if mode not in methods:
            raise ValueError("mode must be 'current' or 'urgent'")
        if isinstance(K, bool) or not isfinite(K) or K <= 0:
            raise ValueError("K must be finite and positive")
        self._method = methods[mode]
        self._K = K
        self._instance = None
        self._sequence = []

    @property
    def sequence(self):
        return tuple(self._sequence)

    def reset(self, instance):
        """Start a fresh episode and return its eight-feature observation."""
        self._instance = instance
        self._rates = job_rates(instance)
        self._remaining = list(range(instance.job_count))
        self._sequence = []
        self._time = 0
        total = sum(instance.processing_times)
        self._total_scale = total or 1
        self._mean_scale = total / instance.job_count or 1
        return self._observe()

    def _observe(self):
        time = self._time / self._total_scale
        count = len(self._remaining)
        if not count:
            return (time, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        previous = self._sequence[-1] if self._sequence else -1
        self._features = candidate_features(
            self._instance, self._remaining, previous, self._time, self._rates
        )
        setups, _, slacks, weight_scores = self._features
        return (
            time,
            count / self._instance.job_count,
            sum(slack < 0 for slack in slacks) / count,
            min(slacks) / self._total_scale,
            median(slacks) / self._total_scale,
            sum(setups) / count / self._mean_scale,
            min(setups) / self._mean_scale,
            sum(weight_scores) / count,
        )

    def step(self, action_id):
        """Apply a weight ID and return (observation, reward, done, info)."""
        if self._instance is None:
            raise RuntimeError("Call reset before step")
        if not self._remaining:
            raise RuntimeError("Episode is finished; call reset before step")
        validate_weight_id(action_id)
        choice = select_candidate(
            self._instance, self._remaining, self._features, self._method, action_id
        )
        job = self._remaining[choice]
        completion = self._features[1][choice]
        cost = self._instance.weights[job] * max(0, completion - self._instance.due_dates[job])
        reward = -cost / self._K
        self._remaining.pop(choice)
        self._sequence.append(job)
        self._time = completion
        return self._observe(), reward, not self._remaining, {
            "job_id": job,
            "completion_time": completion,
            "weighted_tardiness": cost,
        }
