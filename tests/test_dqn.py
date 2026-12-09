from argparse import Namespace
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    import torch
except (ImportError, OSError) as error:
    TORCH_ERROR = str(error)
else:
    from src.dqn import Agent, DQNConfig, bellman_targets, greedy_action, load_checkpoint

    TORCH_ERROR = ""


@unittest.skipIf(TORCH_ERROR, f"CPU PyTorch unavailable: {TORCH_ERROR}")
class DQNTests(unittest.TestCase):
    def test_terminal_target_does_not_bootstrap(self):
        def target(states):
            torch.testing.assert_close(states, torch.tensor([[1.0]]))
            return torch.tensor([[4.0, 9.0]])

        values = bellman_targets(
            target, torch.tensor([-2.0, -3.0]), torch.tensor([[99.0], [1.0]]),
            torch.tensor([True, False]), gamma=1.0,
        )
        torch.testing.assert_close(values, torch.tensor([-2.0, 6.0]))

    def test_double_targets_select_online_action_and_evaluate_target(self):
        def online(states):
            torch.testing.assert_close(states, torch.tensor([[1.0]]))
            return torch.tensor([[12.0, -4.0]])

        def target(states):
            torch.testing.assert_close(states, torch.tensor([[1.0]]))
            return torch.tensor([[4.0, 9.0]])

        values = bellman_targets(target, torch.tensor([-2.0, -3.0]), torch.tensor([[99.0], [1.0]]),
                                 torch.tensor([True, False]), gamma=1.0, online=online)
        # Online chooses action 0; target's maximum (action 1) must not be used.
        torch.testing.assert_close(values, torch.tensor([-2.0, 1.0]))

    def test_all_terminal_targets_never_evaluate_next_states(self):
        def forbidden(_):
            raise AssertionError("Terminal transitions must not bootstrap")

        rewards = torch.tensor([-2.0, -3.0])
        values = bellman_targets(forbidden, rewards, torch.full((2, 8), float("nan")),
                                 torch.tensor([True, True]), gamma=1.0, online=forbidden)
        torch.testing.assert_close(values, rewards)

    def check_device_update_and_checkpoint(self, device, observation="summary", algorithm="dqn", learning_rate=.001):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        config = replace(DQNConfig(), batch_size=2, warmup_steps=2, learning_rate=learning_rate)
        agent = Agent(config, 42, device, observation=observation, algorithm=algorithm)
        self.assertEqual(agent.optimizer.param_groups[0]["lr"], learning_rate)
        schema = observation
        observation = (0.1,) * (28 if schema == "recommended" else 8)
        before = [parameter.detach().clone() for parameter in agent.online.parameters()]
        agent.observe(observation, 0, -1.0, observation, False)
        agent.observe(observation, 1, -2.0, observation, True)
        self.assertEqual(agent.updates, 1)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, agent.online.parameters())))
        self.assertTrue(all(parameter.device.type == device.split(":")[0]
                            for parameter in agent.online.parameters()))
        self.assertIsNotNone(agent.max_loss)
        expected = greedy_action(agent.online, observation)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"hyperparameters": asdict(config), "model": agent.online.state_dict(),
                        **({"algorithm": algorithm} if algorithm != "dqn" else {}),
                        **({"observation": schema, "observation_size": 28} if schema == "recommended" else {})}, path)
            restored, _ = load_checkpoint(path, device)
            self.assertEqual(restored.algorithm, algorithm)
            self.assertEqual(greedy_action(restored, observation), expected)
            portable, _ = load_checkpoint(path)
            self.assertEqual(next(portable.parameters()).device.type, "cpu")
            for original, loaded in zip(agent.online.parameters(), portable.parameters()):
                torch.testing.assert_close(original.detach().cpu(), loaded)

    def test_cpu_update_and_checkpoint(self):
        self.check_device_update_and_checkpoint("cpu")

    def test_recommended_cpu_update_and_checkpoint(self):
        self.check_device_update_and_checkpoint("cpu", "recommended")

    def test_double_cpu_update_and_checkpoint(self):
        self.check_device_update_and_checkpoint("cpu", "recommended", "double_dqn")

    def test_low_lr_cpu_update_and_checkpoint(self):
        self.check_device_update_and_checkpoint("cpu", "recommended", learning_rate=.0003)

    def test_cuda_request_never_silently_falls_back(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                Agent(DQNConfig(), 42, "cuda:0")

    def check_training_export(self, device, observation="summary", algorithm="dqn", learning_rate=.001):
        from scripts import train_dqn
        from src import dqn
        from test_simulator import INSTANCE

        config = replace(DQNConfig(), batch_size=2)
        args = Namespace(device=device, mode="current", seed=42, episodes=2,
                         warmup_steps=2, log_interval=100, observation=observation,
                         algorithm=algorithm, learning_rate=learning_rate)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch.object(train_dqn, "load_split", return_value=[INSTANCE]), \
                    patch.object(train_dqn, "reward_scale", return_value=10), \
                    patch.object(dqn, "DQNConfig", return_value=config):
                train_dqn.train(args, output, torch, dqn)
            selected = json.loads((output / "selected.json").read_text(encoding="utf-8"))
            self.assertEqual(selected["device"], device)
            self.assertEqual(selected["observation"], observation)
            self.assertEqual(selected["observation_size"], 28 if observation == "recommended" else 8)
            self.assertEqual(selected["algorithm"], algorithm)
            self.assertEqual(selected["hyperparameters"]["learning_rate"], learning_rate)
            self.assertEqual(selected["steps"], 4)
            self.assertEqual(selected["updates"], 3)
            self.assertTrue(selected["parameters_changed"])
            checkpoint = torch.load(output / selected["checkpoint"], weights_only=True)
            self.assertTrue(all(value.device.type == "cpu" for value in checkpoint["model"].values()))
            self.assertTrue((output / "validation_0002.csv").is_file())

    def test_cpu_training_export(self):
        self.check_training_export("cpu")

    def test_recommended_cpu_training_export(self):
        self.check_training_export("cpu", "recommended")

    def test_low_lr_cpu_training_export(self):
        self.check_training_export("cpu", "recommended", learning_rate=.0003)

    def test_double_cpu_training_export(self):
        self.check_training_export("cpu", "recommended", algorithm="double_dqn")

    @unittest.skipUnless(not TORCH_ERROR and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_update_and_portable_checkpoint(self):
        self.check_device_update_and_checkpoint("cuda:0")

    @unittest.skipUnless(not TORCH_ERROR and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_training_export(self):
        self.check_training_export("cuda:0")

    @unittest.skipUnless(not TORCH_ERROR and torch.cuda.is_available(), "CUDA unavailable")
    def test_recommended_cuda_training_export(self):
        self.check_training_export("cuda:0", "recommended")

    @unittest.skipUnless(not TORCH_ERROR and torch.cuda.is_available(), "CUDA unavailable")
    def test_low_lr_cuda_training_export(self):
        self.check_training_export("cuda:0", "recommended", learning_rate=.0003)

    @unittest.skipUnless(not TORCH_ERROR and torch.cuda.is_available(), "CUDA unavailable")
    def test_double_cuda_training_export(self):
        self.check_training_export("cuda:0", "recommended", algorithm="double_dqn")
