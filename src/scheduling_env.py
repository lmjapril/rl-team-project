"""One-job-per-step WTSDS environment for discrete weight selection."""

from math import isfinite
from statistics import median

from .static_rules import WEIGHTS, candidate_features, job_rates, select_candidate, validate_weight_id


SUMMARY_FEATURES = (
    "normalized_time", "remaining_fraction", "overdue_fraction", "minimum_slack",
    "median_slack", "mean_setup", "minimum_setup", "mean_weight_rate_score",
)
RECOMMENDED_FEATURES = tuple(
    f"action_{action}_{feature}"
    for action in range(len(WEIGHTS))
    for feature in ("processing_time", "weight", "slack", "setup")
)
OBSERVATION_FEATURES = {"summary": SUMMARY_FEATURES, "recommended": SUMMARY_FEATURES + RECOMMENDED_FEATURES}


def observation_size(observation):
    if observation not in OBSERVATION_FEATURES:
        raise ValueError("observation must be 'summary' or 'recommended'")
    return len(OBSERVATION_FEATURES[observation])


class SchedulingEnv:
    def __init__(self, mode, *, K, observation="summary"):
        methods = {"current": "Static Current", "urgent": "Static Urgent"}
        if mode not in methods:
            raise ValueError("mode must be 'current' or 'urgent'")
        if isinstance(K, bool) or not isfinite(K) or K <= 0:
            raise ValueError("K must be finite and positive")
        self._method = methods[mode]
        self.observation = observation
        self.observation_size = observation_size(observation)
        self._K = K
        self._instance = None
        self._sequence = []

    @property
    def sequence(self):
        return tuple(self._sequence)

    def reset(self, instance):
        """Start a fresh episode using the selected 8- or 28-feature schema."""
        self._instance = instance
        self._rates = job_rates(instance)
        self._remaining = list(range(instance.job_count))
        self._sequence = []
        self._time = 0
        total = sum(instance.processing_times)
        self._total_scale = total or 1
        self._mean_scale = total / instance.job_count or 1
        self._weight_scale = max(instance.weights) or 1
        return self._observe()

    def _observe(self):
        time = self._time / self._total_scale
        count = len(self._remaining)
        if not count:
            return (time,) + (0.0,) * (self.observation_size - 1)
        previous = self._sequence[-1] if self._sequence else -1
        self._features = candidate_features(
            self._instance, self._remaining, previous, self._time, self._rates
        )
        setups, _, slacks, weight_scores = self._features
        summary = (
            time,
            count / self._instance.job_count,
            sum(slack < 0 for slack in slacks) / count,
            min(slacks) / self._total_scale,
            median(slacks) / self._total_scale,
            sum(setups) / count / self._mean_scale,
            min(setups) / self._mean_scale,
            sum(weight_scores) / count,
        )
        if self.observation == "summary":
            return summary
        details = []
        for action in range(len(WEIGHTS)):
            offset = select_candidate(self._instance, self._remaining, self._features, self._method, action)
            job = self._remaining[offset]
            details.extend((
                self._instance.processing_times[job] / self._mean_scale,
                self._instance.weights[job] / self._weight_scale,
                slacks[offset] / self._total_scale,
                setups[offset] / self._mean_scale,
            ))
        return summary + tuple(details)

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
