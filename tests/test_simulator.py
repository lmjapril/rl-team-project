import unittest
from decimal import Decimal

from src.simulator import evaluate_sequence
from src.wtsds import WTSDSInstance


INSTANCE = WTSDSInstance(
    instance_id=1,
    job_count=2,
    processing_times=(3, 4),
    weights=(2, 3),
    due_dates=(4, 8),
    setup=((0, 5), (1, 0)),
    initial_setup=(2, 7),
    tau=Decimal("0.3"),
    r=Decimal("0.25"),
    eta=Decimal("0.25"),
)


class EvaluateSequenceTests(unittest.TestCase):
    def test_initial_setup_and_directional_setup(self):
        result = evaluate_sequence(INSTANCE, [0, 1])
        first, second = result.jobs
        self.assertEqual((first.previous_job_id, second.previous_job_id), (-1, 0))
        self.assertEqual((first.setup_time, second.setup_time), (2, 5))
        self.assertEqual((first.start_time, second.start_time), (2, 10))
        self.assertEqual((first.completion_time, second.completion_time), (5, 14))
        self.assertEqual((first.tardiness, second.tardiness), (1, 6))
        self.assertEqual((first.weighted_tardiness, second.weighted_tardiness), (2, 18))
        self.assertEqual(result.total_weighted_tardiness, 20)
        self.assertEqual(result.total_setup_time, 7)
        self.assertEqual(result.makespan, 14)
        self.assertEqual(result.tardy_job_count, 2)

    def test_invalid_sequences_are_rejected(self):
        for sequence in ([0, 0], [0], [0, 2], [-1, 1], [False, 1]):
            with self.subTest(sequence=sequence):
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    evaluate_sequence(INSTANCE, sequence)
