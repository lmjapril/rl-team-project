import unittest

try:
    import torch
except (ImportError, OSError) as error:
    TORCH_ERROR = str(error)
else:
    from src.dqn import bellman_targets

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
