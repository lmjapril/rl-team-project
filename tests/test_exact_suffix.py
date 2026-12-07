import unittest
from dataclasses import replace
from decimal import Decimal

from scripts.evaluate_tail_repair import repair_tail
from src.exact_suffix import MAX_SUFFIX_JOBS, SuffixOrder, solve_suffix
from src.simulator import evaluate_sequence
from src.wtsds import WTSDSInstance


INSTANCE = WTSDSInstance(
    instance_id=1, job_count=3, processing_times=(2, 3, 4),
    weights=(2, 3, 1), due_dates=(11, 17, 0),
    setup=((0, 7, 8), (2, 0, 9), (4, 1, 0)), initial_setup=(9, 12, 6),
    tau=Decimal("0.3"), r=Decimal("0.5"), eta=Decimal("0.5"),
)


class ExactSuffixTests(unittest.TestCase):
    def test_repair_preserves_the_original_order_on_a_tie(self):
        instance = replace(INSTANCE, due_dates=(100, 100, 100))
        original = evaluate_sequence(instance, (2, 1, 0))
        repaired, prefix_cost, before, after = repair_tail(instance, original, 2)
        self.assertIs(repaired, original)
        self.assertEqual((prefix_cost, before, after), (0, 0, 0))

    def test_repair_reorders_a_strictly_better_tail(self):
        original = evaluate_sequence(INSTANCE, (2, 0, 1))
        repaired, prefix_cost, before, after = repair_tail(INSTANCE, original, 2)
        self.assertEqual(repaired.jobs[:1], original.jobs[:1])
        self.assertEqual(tuple(job.job_id for job in repaired.jobs[1:]), (1, 0))
        self.assertEqual((prefix_cost, before, after), (10, 37, 14))
        self.assertEqual(repaired.total_weighted_tardiness, prefix_cost + after)

    def test_fixed_time_and_asymmetric_setup(self):
        result = solve_suffix(INSTANCE, 10, 2, [1, 0])
        # 2 -> 0 -> 1 completes at 16 and 26, costing 10 + 27.
        # 2 -> 1 -> 0 completes at 14 and 18, costing 0 + 14.
        self.assertEqual(result.by_first_job, {
            0: SuffixOrder(37, (0, 1)),
            1: SuffixOrder(14, (1, 0)),
        })
        self.assertEqual(result.best, SuffixOrder(14, (1, 0)))
        self.assertEqual(result.optimal_first_jobs, (1,))
        full = evaluate_sequence(INSTANCE, (2, *result.best.sequence))
        self.assertEqual(result.best.cost, sum(job.weighted_tardiness for job in full.jobs[1:]))

    def test_ties_keep_all_optimal_first_jobs_and_lexicographic_orders(self):
        instance = replace(INSTANCE, due_dates=(100, 100, 100))
        result = solve_suffix(instance, 0, -1, [2, 0, 1])
        self.assertEqual(result.best, SuffixOrder(0, (0, 1, 2)))
        self.assertEqual(result.optimal_first_jobs, (0, 1, 2))
        self.assertEqual(result.by_first_job, {
            0: SuffixOrder(0, (0, 1, 2)),
            1: SuffixOrder(0, (1, 0, 2)),
            2: SuffixOrder(0, (2, 0, 1)),
        })

    def test_initial_setup_and_empty_suffix(self):
        self.assertEqual(solve_suffix(INSTANCE, 0, -1, [2]).best, SuffixOrder(10, (2,)))
        result = solve_suffix(INSTANCE, 10, 2, [])
        self.assertEqual(result.best, SuffixOrder(0, ()))
        self.assertEqual(result.optimal_first_jobs, ())

    def test_enumeration_limit(self):
        with self.assertRaisesRegex(ValueError, "at most"):
            solve_suffix(INSTANCE, 0, -1, range(MAX_SUFFIX_JOBS + 1))
