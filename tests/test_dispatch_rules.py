import unittest
from dataclasses import replace
from decimal import Decimal

from src.dispatch_rules import atcs, edd, minimum_setup, spt
from src.wtsds import WTSDSInstance


INSTANCE = WTSDSInstance(
    instance_id=1,
    job_count=3,
    processing_times=(2, 2, 2),
    weights=(8, 2, 1),
    due_dates=(2, 11, 2),
    setup=((0, 1, 4), (7, 0, 2), (6, 9, 0)),
    initial_setup=(8, 1, 8),
    tau=Decimal("0.3"),
    r=Decimal("0.25"),
    eta=Decimal("0.25"),
)


class DispatchRuleTests(unittest.TestCase):
    def test_edd_and_spt_break_ties_by_job_id(self):
        self.assertEqual(edd(INSTANCE), [0, 2, 1])
        self.assertEqual(spt(replace(INSTANCE, processing_times=(4, 2, 2))), [1, 2, 0])

    def test_minimum_setup_uses_initial_setup_and_outgoing_row(self):
        self.assertEqual(minimum_setup(INSTANCE), [1, 2, 0])
        tied = replace(INSTANCE, initial_setup=(0, 0, 0), setup=((0, 1, 1), *INSTANCE.setup[1:]))
        self.assertEqual(minimum_setup(tied), [0, 1, 2])

    def test_atcs_uses_completion_time_and_handles_zero_mean_setup(self):
        instance = replace(
            INSTANCE,
            initial_setup=(8, 8, 8),
            setup=((0, 0, 0), *INSTANCE.setup[1:]),
        )
        # Equal initial setups leave job 0 ahead by weight. Its completion is
        # 8 + 2 = 10, so both later candidates have zero slack and job 1 wins.
        # At time 2, job 1 would score exp(-7/4) < job 2's 1/2.
        self.assertEqual(atcs(instance), [0, 1, 2])

    def test_atcs_penalizes_setup_and_includes_zero_weight(self):
        instance = replace(
            INSTANCE, weights=(2, 2, 0), due_dates=(2, 2, 2), initial_setup=(9, 0, 0)
        )
        # The positive-weight jobs start at equal urgency, and job 0's
        # setup gives it a score of exp(-9/6) versus job 1's score of 1.
        self.assertEqual(atcs(instance), [1, 0, 2])

    def test_atcs_ties_and_invalid_parameters(self):
        tied = replace(
            INSTANCE, weights=(1, 1, 1), due_dates=(2, 2, 2),
            initial_setup=(0, 0, 0), setup=((0, 0, 0),) * 3,
        )
        self.assertEqual(atcs(tied), [0, 1, 2])
        for parameter in ("k1", "k2"):
            for value in (0, -1, float("inf"), float("nan")):
                with self.subTest(parameter=parameter, value=value):
                    with self.assertRaisesRegex(ValueError, parameter):
                        atcs(INSTANCE, **{parameter: value})
