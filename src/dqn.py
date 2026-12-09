"""CPU/CUDA DQN for selecting WTSDS weight IDs."""

from dataclasses import dataclass
from math import isfinite
from random import Random

import torch
from torch import nn

from .static_rules import WEIGHTS
from .scheduling_env import observation_size

ALGORITHMS = ("dqn", "double_dqn")


@dataclass(frozen=True)
class DQNConfig:
    hidden_size: int = 64
    gamma: float = 1.0
    learning_rate: float = 0.001
    batch_size: int = 64
    replay_capacity: int = 50_000
    warmup_steps: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 36_000
    target_update_steps: int = 1_000


def resolve_device(device):
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda:<index>")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; check the PyTorch build and NVIDIA driver")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is not visible")
        device = torch.device("cuda", index)
    return device


def network(hidden_size, device="cpu", *, observation="summary"):
    # Initialize on CPU so the same seed gives the original initial weights.
    model = nn.Sequential(
        nn.Linear(observation_size(observation), hidden_size, device="cpu"), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size, device="cpu"), nn.ReLU(),
        nn.Linear(hidden_size, len(WEIGHTS), device="cpu"),
    ).to(device)
    model.observation = observation
    return model


def checkpoint_observation(checkpoint):
    """Legacy checkpoints without schema metadata are the original 8-feature model."""
    observation = checkpoint.get("observation", "summary")
    size = observation_size(observation)
    if checkpoint.get("observation_size", size) != size:
        raise ValueError("Checkpoint observation schema and size disagree")
    return observation


def checkpoint_algorithm(checkpoint):
    algorithm = checkpoint.get("algorithm", "dqn")
    if algorithm not in ALGORITHMS:
        raise ValueError("Checkpoint algorithm must be dqn or double_dqn")
    return algorithm


@torch.inference_mode()
def greedy_action(model, observation):
    if len(observation) != model[0].in_features:
        raise ValueError(f"Model expects {model[0].in_features} observation values, got {len(observation)}")
    device = next(model.parameters()).device
    return int(model(torch.tensor(observation, dtype=torch.float32, device=device)).argmax())


@torch.no_grad()
def bellman_targets(target, rewards, next_states, done, gamma, *, online=None):
    """Vanilla DQN by default; Double DQN uses online selection / target evaluation."""
    values = rewards.clone()
    continuing = ~done
    if continuing.any():
        states = next_states[continuing]
        next_values = target(states)
        if online is None:
            bootstrap = next_values.amax(dim=1)
        else:
            actions = online(states).argmax(dim=1, keepdim=True)
            bootstrap = next_values.gather(1, actions).squeeze(1)
        values[continuing] += gamma * bootstrap
    return values


class Agent:
    def __init__(self, config, seed, device="cpu", *, observation="summary", algorithm="dqn"):
        if algorithm not in ALGORITHMS:
            raise ValueError("algorithm must be dqn or double_dqn")
        if not isfinite(config.learning_rate) or config.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.config = config
        self.algorithm = algorithm
        self.device = resolve_device(device)
        torch.random.default_generator.manual_seed(seed)
        self.online = network(config.hidden_size, self.device, observation=observation)
        self.target = network(config.hidden_size, self.device, observation=observation).eval()
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.loss = nn.SmoothL1Loss()
        self.replay = []
        self.exploration = Random(seed)
        self.sampling = Random(seed + 1)
        self.steps = 0
        self.updates = 0
        self.max_loss = None

    @property
    def epsilon(self):
        config = self.config
        progress = min(1.0, self.steps / config.epsilon_decay_steps)
        return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)

    def action(self, observation):
        if self.exploration.random() < self.epsilon:
            return self.exploration.randrange(len(WEIGHTS))
        return greedy_action(self.online, observation)

    def observe(self, state, action, reward, next_state, done):
        config = self.config
        transition = (state, action, reward, next_state, done)
        if len(self.replay) < config.replay_capacity:
            self.replay.append(transition)
        else:
            self.replay[self.steps % config.replay_capacity] = transition
        self.steps += 1
        if self.steps < config.warmup_steps or len(self.replay) < config.batch_size:
            return
        states, actions, rewards, next_states, terminals = zip(
            *self.sampling.sample(self.replay, config.batch_size)
        )
        predicted = self.online(torch.tensor(states, dtype=torch.float32, device=self.device)).gather(
            1, torch.tensor(actions, device=self.device).unsqueeze(1)
        ).squeeze(1)
        expected = bellman_targets(
            self.target, torch.tensor(rewards, dtype=torch.float32, device=self.device),
            torch.tensor(next_states, dtype=torch.float32, device=self.device),
            torch.tensor(terminals, device=self.device), config.gamma,
            online=self.online if self.algorithm == "double_dqn" else None,
        )
        loss = self.loss(predicted, expected)
        loss_value = loss.item()
        if not isfinite(loss_value):
            raise RuntimeError(f"Non-finite DQN loss at training step {self.steps}: {loss_value}")
        self.max_loss = loss_value if self.max_loss is None else max(self.max_loss, loss_value)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.steps % config.target_update_steps == 0:
            self.target.load_state_dict(self.online.state_dict())


def load_checkpoint(path, device="cpu"):
    device = resolve_device(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    algorithm = checkpoint_algorithm(checkpoint)
    observation = checkpoint_observation(checkpoint)
    if checkpoint["model"]["0.weight"].shape[1] != observation_size(observation):
        raise ValueError("Checkpoint input weights disagree with its observation schema")
    model = network(checkpoint["hyperparameters"]["hidden_size"], device, observation=observation)
    model.algorithm = algorithm
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint
