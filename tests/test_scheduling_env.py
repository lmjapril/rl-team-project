import unittest
from dataclasses import replace
from math import fsum, isfinite
from random import Random

from scripts.generate_validation import CONDITIONS, generate
from src.scheduling_env import SchedulingEnv
from src.simulator import evaluate_sequence
from src.static_rules import WEIGHTS, static_sequence
from test_simulator import INSTANCE


MODES = (("current", "Static Current"), ("urgent", "Static Urgent"))


class SchedulingEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = Random(20261208)
        cls.instances = [generate(rng, i, *condition) for i, condition in enumerate(CONDITIONS, 1)]

    def assert_observation(self, observation):
        self.assertEqual(len(observation), 8)
        self.assertTrue(all(map(isfinite, observation)))

    def check_episode(self, env, instance, actions, K):
        self.assert_observation(env.reset(instance))
        rewards, steps = [], []
        for index, action in enumerate(actions, 1):
            observation, reward, done, info = env.step(action)
            self.assert_observation(observation)
            self.assertEqual(done, index == instance.job_count)
            self.assertEqual(reward, -info["weighted_tardiness"] / K)
            steps.append(info)
            rewards.append(reward)
        self.assertEqual(sorted(env.sequence), list(range(instance.job_count)))
        result = evaluate_sequence(instance, env.sequence)
        for info, job in zip(steps, result.jobs, strict=True):
            self.assertEqual(info, {
                "job_id": job.job_id,
                "completion_time": job.completion_time,
                "weighted_tardiness": job.weighted_tardiness,
            })
        self.assertAlmostEqual(fsum(rewards), -result.total_weighted_tardiness / K)
        self.assertEqual(observation, (result.makespan / sum(instance.processing_times),) + (0.0,) * 7)
        return result

    def test_fixed_actions_match_static(self):
        for mode, method in MODES:
            env = SchedulingEnv(mode, K=1)
            for instance in self.instances:
                for action in range(len(WEIGHTS)):
                    with self.subTest(mode=mode, instance=instance.instance_id, action=action):
                        expected = static_sequence(instance, method, action)
                        result = self.check_episode(env, instance, [action] * instance.job_count, 1)
                        self.assertEqual(env.sequence, tuple(expected))
                        self.assertEqual(result, evaluate_sequence(instance, expected))

    def test_random_actions_complete_and_rewards_match_at_both_scales(self):
        rng = Random(53081)
        for instance in self.instances:
            actions = [rng.randrange(len(WEIGHTS)) for _ in range(60)]
            for mode, _ in MODES:
                for scale in (1, 7.5):
                    with self.subTest(mode=mode, instance=instance.instance_id, K=scale):
                        self.check_episode(SchedulingEnv(mode, K=scale), instance, actions, scale)

    def test_same_job_history_produces_same_observations(self):
        # Equal outgoing setup times give both candidates the same lookahead term.
        instance = replace(INSTANCE, setup=((0, 5), (5, 0)))
        current, urgent = (SchedulingEnv(mode, K=1) for mode, _ in MODES)
        expected_initial = (0, 1, 1, -3 / 7, -2 / 7, 4.5 / 3.5, 2 / 3.5, 0.5)
        self.assertEqual(current.reset(instance), expected_initial)
        self.assertEqual(urgent.reset(instance), expected_initial)
        self.assertEqual(current.step(0), urgent.step(0))
        self.assertEqual(current.sequence, (1,))
        self.assertEqual(current.step(4), urgent.step(4))
        self.assertEqual(current.sequence, (1, 0))

    def test_zero_processing_has_finite_observations(self):
        instance = replace(INSTANCE, processing_times=(0, 0), weights=(0, 3))
        for mode, _ in MODES:
            env = SchedulingEnv(mode, K=1)
            self.assertEqual(env.reset(instance), (0, 1, 0, 1, 1.5, 4.5, 2, 0.5))
            observation, _, done, _ = env.step(3)
            self.assertFalse(done)
            self.assert_observation(observation)
            observation, _, done, _ = env.step(3)
            self.assertTrue(done)
            self.assert_observation(observation)
            self.assertEqual(observation[1:], (0.0,) * 7)

    def test_invalid_steps_leave_episode_unchanged(self):
        env = SchedulingEnv("current", K=1)
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(INSTANCE)
        for invalid in (-1, 5, 0.0, False, "0"):
            with self.assertRaises(ValueError):
                env.step(invalid)
            self.assertEqual(env.sequence, ())
        env.step(0)
        env.step(0)
        completed = env.sequence
        self.assertEqual(sorted(completed), [0, 1])
        with self.assertRaises(RuntimeError):
            env.step(0)
        self.assertEqual(env.sequence, completed)

    def test_configuration_validation(self):
        with self.assertRaises(ValueError):
            SchedulingEnv("all", K=1)
        for scale in (False, 0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                SchedulingEnv("current", K=scale)

    def test_recommended_blocks_describe_the_actual_action_candidates(self):
        original = SchedulingEnv("current", K=1).reset(INSTANCE)
        extended = SchedulingEnv("current", K=1, observation="recommended").reset(INSTANCE)
        self.assertEqual(extended[:8], original)
        self.assertEqual(len(extended), 28)
        job0 = (6 / 7, 2 / 3, -1 / 7, 4 / 7)
        job1 = (8 / 7, 1, -3 / 7, 2)
        self.assertEqual(extended[8:], job1 + job1 + job0 + job1 + job1)

    def test_recommended_schema_does_not_change_actions_rewards_or_dynamics(self):
        for mode, _ in MODES:
            for instance in self.instances[:2]:
                original = SchedulingEnv(mode, K=7.5)
                extended = SchedulingEnv(mode, K=7.5, observation="recommended")
                self.assertEqual(extended.reset(instance)[:8], original.reset(instance))
                actions = [index % 5 for index in range(instance.job_count)]
                for action in actions:
                    a, b = original.step(action), extended.step(action)
                    self.assertEqual(a[0], b[0][:8])
                    self.assertEqual(a[1:], b[1:])
                    self.assertEqual(len(b[0]), 28)
                    self.assertTrue(all(map(isfinite, b[0])))
                self.assertEqual(original.sequence, extended.sequence)
                self.assertEqual(b[0][1:], (0.0,) * 27)

    def test_recommended_zero_denominators_are_finite(self):
        instance = replace(INSTANCE, processing_times=(0, 0), weights=(0, 0))
        env = SchedulingEnv("current", K=1, observation="recommended")
        self.assertTrue(all(map(isfinite, env.reset(instance))))
        for action in (0, 2):
            self.assertTrue(all(map(isfinite, env.step(action)[0])))
        with self.assertRaises(ValueError):
            SchedulingEnv("current", K=1, observation="unknown")
