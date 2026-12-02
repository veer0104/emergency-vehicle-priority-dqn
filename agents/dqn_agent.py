import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, state):
        return self.layers(state)


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.memory.append((
            state,
            action,
            reward,
            next_state,
            done,
        ))

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)

        states = np.array([item[0] for item in batch], dtype=np.float32)
        actions = np.array([item[1] for item in batch], dtype=np.int64)
        rewards = np.array([item[2] for item in batch], dtype=np.float32)
        next_states = np.array([item[3] for item in batch], dtype=np.float32)
        dones = np.array([item[4] for item in batch], dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


class DQNAgent:
    def __init__(
        self,
        state_size=9,
        action_size=3,
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.985,
        batch_size=64,
        replay_capacity=10000,
        target_update_frequency=10,
        device=None,
    ):
        self.state_size = state_size
        self.action_size = action_size

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.policy_network = QNetwork(
            state_size,
            action_size,
        ).to(self.device)

        self.target_network = QNetwork(
            state_size,
            action_size,
        ).to(self.device)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=learning_rate,
        )

        self.loss_function = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(replay_capacity)

        self.training_steps = 0

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        self.policy_network.eval()

        with torch.no_grad():
            q_values = self.policy_network(state_tensor)

        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(
            state,
            action,
            reward,
            next_state,
            done,
        )

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size
        )

        states = torch.tensor(
            states,
            dtype=torch.float32,
            device=self.device,
        )

        actions = torch.tensor(
            actions,
            dtype=torch.int64,
            device=self.device,
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(1)

        next_states = torch.tensor(
            next_states,
            dtype=torch.float32,
            device=self.device,
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(1)

        self.policy_network.train()

        predicted_q_values = self.policy_network(states).gather(
            1,
            actions,
        )

        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(
                dim=1,
                keepdim=True,
            )[0]

            target_q_values = rewards + (
                self.gamma * next_q_values * (1.0 - dones)
            )

        loss = self.loss_function(
            predicted_q_values,
            target_q_values,
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=1.0,
        )

        self.optimizer.step()

        self.training_steps += 1

        return float(loss.item())

    def update_target_network(self):
        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon * self.epsilon_decay,
        )

    def save(self, file_path):
        checkpoint = {
            "state_size": self.state_size,
            "action_size": self.action_size,
            "policy_network_state_dict": self.policy_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "training_steps": self.training_steps,
        }

        torch.save(checkpoint, file_path)

    def load(self, file_path):
        checkpoint = torch.load(
            file_path,
            map_location=self.device,
        )

        self.policy_network.load_state_dict(
            checkpoint["policy_network_state_dict"]
        )

        self.target_network.load_state_dict(
            checkpoint["target_network_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.epsilon = checkpoint.get(
            "epsilon",
            self.epsilon_end,
        )

        self.training_steps = checkpoint.get(
            "training_steps",
            0,
        )

        self.policy_network.eval()
        self.target_network.eval()
