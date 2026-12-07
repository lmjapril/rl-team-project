"""CPU DQN for selecting WTSDS weight IDs."""

from dataclasses import dataclass
from math import isfinite
from random import Random

import torch
from torch import nn

from .static_rules import WEIGHTS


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


def network(hidden_size):
    return nn.Sequential(
        nn.Linear(8, hidden_size, device="cpu"), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size, device="cpu"), nn.ReLU(),
        nn.Linear(hidden_size, len(WEIGHTS), device="cpu"),
    )


@torch.inference_mode()
def greedy_action(model, observation):
    return int(model(torch.tensor(observation, dtype=torch.float32, device="cpu")).argmax())


@torch.no_grad()
def bellman_targets(target, rewards, next_states, done, gamma):
    values = rewards.clone()
    continuing = ~done
    values[continuing] += gamma * target(next_states[continuing]).amax(dim=1)
    return values


class Agent:
    def __init__(self, config, seed):
        self.config = config
        torch.random.default_generator.manual_seed(seed)
        self.online = network(config.hidden_size)
        self.target = network(config.hidden_size).eval()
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
        predicted = self.online(torch.tensor(states, dtype=torch.float32, device="cpu")).gather(
            1, torch.tensor(actions, device="cpu").unsqueeze(1)
        ).squeeze(1)
        expected = bellman_targets(
            self.target, torch.tensor(rewards, dtype=torch.float32, device="cpu"),
            torch.tensor(next_states, dtype=torch.float32, device="cpu"),
            torch.tensor(terminals, device="cpu"), config.gamma,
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


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = network(checkpoint["hyperparameters"]["hidden_size"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint
