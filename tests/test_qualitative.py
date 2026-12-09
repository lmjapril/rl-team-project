from dataclasses import replace
import unittest

from src.qualitative import common_suffix, ranked_cases, trace_policy
from src.static_rules import WEIGHTS, static_sequence
from test_simulator import INSTANCE


class QualitativeTests(unittest.TestCase):
    def test_traces_match_static_rules_and_cost_accounting(self):
        for action in range(len(WEIGHTS)):
            with self.subTest(action=action):
                result, rows = trace_policy(INSTANCE, lambda _, action=action: (action, (1, 2, 3, 4, 5)))
                self.assertEqual([job.job_id for job in result.jobs], static_sequence(INSTANCE, "Static Current", action))
                self.assertEqual(sum(row["weighted_tardiness"] for row in rows), result.total_weighted_tardiness)
                self.assertEqual(rows[0]["current_time"], 0)
                self.assertEqual(rows[1]["previous_job_id"], rows[0]["job_id"])
                self.assertEqual(rows[1]["current_time"], rows[0]["completion_time"])
                for row in rows:
                    self.assertEqual(row[f"action_{action}_job"], row["job_id"])
                    self.assertEqual(row["q_4"], 5)

    def test_exact_common_state_separates_selection_loss(self):
        state, jobs, choices = common_suffix(INSTANCE, {
            "setup": lambda _: (2, ()), "importance": lambda _: (3, ()),
        })
        self.assertEqual(state["prefix_length"], 0)
        self.assertEqual(state["remaining_jobs"], [0, 1])
        self.assertEqual({row["job_id"]: row["forced_suffix_cost"] for row in jobs}, {0: 20, 1: 31})
        setup, importance = choices
        self.assertEqual(setup["total_loss"], 0)
        self.assertEqual(importance["menu_loss"], 0)
        self.assertEqual(importance["selection_loss"], 11)
        self.assertEqual(importance["total_loss"], 11)

    def test_prefix_cost_is_excluded_from_conditional_suffix(self):
        state, jobs, choices = common_suffix(INSTANCE, {"static": lambda _: (2, ())}, remaining_count=1)
        self.assertEqual(state["prefix_sequence"], [0])
        self.assertEqual(state["current_time"], 5)
        self.assertEqual(jobs[0]["forced_suffix_cost"], 18)
        self.assertEqual(choices[0]["C_all"], 18)

    def test_tied_optimal_first_jobs_are_all_preserved(self):
        instance = replace(INSTANCE, due_dates=(100, 100))
        state, jobs, choices = common_suffix(instance, {"static": lambda _: (2, ())})
        self.assertEqual(state["optimal_first_jobs"], [0, 1])
        self.assertTrue(all(row["optimal_first"] for row in jobs))
        self.assertEqual(choices[0]["total_loss"], 0)

    def test_mixed_observation_models_share_the_same_suffix_state(self):
        def summary(state):
            self.assertEqual(len(state), 8)
            return 2, ()

        def recommended(state):
            self.assertEqual(len(state), 28)
            return 3, ()

        recommended.observation = "recommended"
        state, jobs, choices = common_suffix(INSTANCE, {"summary": summary, "recommended": recommended})
        self.assertEqual([row["total_loss"] for row in choices], [0, 11])
        self.assertEqual(state["observation_schemas"], {"summary": "summary", "recommended": "recommended"})
        _, rows = trace_policy(INSTANCE, recommended)
        self.assertIn("action_4_processing_time", rows[0])
        self.assertEqual(rows[0]["action_2_weight"], 2 / 3)

    def test_case_selection_uses_signed_differences_and_stable_ties(self):
        rows = [{"instance_id": number, "atcs": 10, "dqn": cost}
                for number, cost in ((3, 11), (2, 11), (4, 30), (1, 5))]
        ordered, cases = ranked_cases(rows, "atcs", "dqn")
        self.assertEqual([row["instance_id"] for row in ordered], [1, 2, 3, 4])
        self.assertEqual(cases, [("low_delta", 1), ("middle_delta", 2), ("high_delta", 4)])
        self.assertEqual(ranked_cases(rows[:1], "atcs", "dqn")[1], [("low_delta", 3)])
