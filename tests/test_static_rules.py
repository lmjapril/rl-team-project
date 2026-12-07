import unittest
from dataclasses import replace
from decimal import Decimal

from src.simulator import evaluate_sequence
from src.static_rules import METHODS, WEIGHTS, next_setup_means, static_sequence
from src.wtsds import WTSDSInstance


CURRENT, ALL, URGENT = METHODS
INSTANCE = WTSDSInstance(
    instance_id=1,
    job_count=5,
    processing_times=(1,) * 5,
    weights=(1,) * 5,
    due_dates=(10, 11, 12, 13, 14),
    setup=(
        (999, 1, 1, 1, 41),
        (5, 999, 5, 5, 1),
        (20, 20, 999, 20, 20),
        (20, 20, 20, 999, 20),
        (20, 20, 20, 20, 999),
    ),
    initial_setup=(0,) * 5,
    tau=Decimal("0.3"),
    r=Decimal("0.25"),
    eta=Decimal("0.25"),
)


class StaticRuleTests(unittest.TestCase):
    def test_all_and_urgent_choose_different_jobs(self):
        jobs = list(range(5))
        slacks = [9, 10, 11, 12, 13]
        self.assertEqual(next_setup_means(INSTANCE, jobs, slacks, ALL), [11, 4, 20, 20, 20])
        self.assertEqual(next_setup_means(INSTANCE, jobs, slacks, URGENT), [1, 5, 20, 20, 20])
        self.assertEqual(static_sequence(INSTANCE, ALL, 2)[0], 1)
        self.assertEqual(static_sequence(INSTANCE, URGENT, 2)[0], 0)

    def test_lookahead_agrees_with_at_most_three_other_jobs(self):
        for count in range(1, 5):
            with self.subTest(count=count):
                jobs = list(range(count))
                slacks = [0] * count
                self.assertEqual(
                    next_setup_means(INSTANCE, jobs, slacks, ALL),
                    next_setup_means(INSTANCE, jobs, slacks, URGENT),
                )
        self.assertEqual(next_setup_means(INSTANCE, list(range(5)), [0] * 5, URGENT)[0], 1)

    def test_zero_rho_matches_current_and_every_sequence_is_valid(self):
        for weight_id in range(len(WEIGHTS)):
            current = static_sequence(INSTANCE, CURRENT, weight_id)
            for method in METHODS:
                with self.subTest(weight_id=weight_id, method=method):
                    self.assertEqual(static_sequence(INSTANCE, method, weight_id, rho=0), current)
                    result = evaluate_sequence(INSTANCE, static_sequence(INSTANCE, method, weight_id))
                    self.assertEqual(sorted(row.job_id for row in result.jobs), list(range(5)))

    def test_zero_processing_and_weight_have_finite_normalized_scores(self):
        instance = replace(
            INSTANCE, processing_times=(0, 0, 1, 1, 1), weights=(0, 1, 10, 0, 1),
            due_dates=(0, 0, 1, 1, 1),
        )
        self.assertEqual(static_sequence(instance, CURRENT, 3)[0], 1)

    def test_initial_setup_changes_urgency_and_score_ties_use_job_id(self):
        instance = replace(INSTANCE, due_dates=(10,) * 5, initial_setup=(0, 0, 5, 0, 0))
        self.assertEqual(static_sequence(instance, CURRENT, 1)[0], 2)
        self.assertEqual(static_sequence(instance, CURRENT, 2)[0], 0)
