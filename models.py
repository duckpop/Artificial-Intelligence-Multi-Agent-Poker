import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from replay_buffer import ReplayBuffer

# Simple MLP
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden=(128,128)):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class DQNTrainer:
    """
    Per-agent DQN trainer (can be used in its own thread/process).
    Training is local to the trainer: the trainer has its own replay buffer and model.
    """
    def __init__(self, obs_dim, n_actions, device='cpu',
                 lr=5e-4, gamma=0.99, buffer_size=1000000, batch_size=256,
                 target_update_freq=500, hidden=(128,128)):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.policy_net = MLP(obs_dim, n_actions, hidden).to(self.device)
        self.target_net = MLP(obs_dim, n_actions, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optim = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.train_steps = 0

        # epsilon schedule
        self.epsilon = 1.0
        self.epsilon_final = 0.05
        self.epsilon_decay = 100000  # decay steps (adjustable)

    def select_action(self, obs, legal_mask=None, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon
        if random.random() < epsilon:
            if legal_mask is not None:
                legal = np.nonzero(legal_mask)[0]
                if len(legal) == 0:
                    return 0
                return int(np.random.choice(legal))
            else:
                return int(random.randrange(self.n_actions))
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.policy_net(x).cpu().numpy()[0]
        if legal_mask is not None:
            illegal = (legal_mask == 0)
            q[illegal] = -1e9
        return int(q.argmax())

    def store_transition(self, obs, action, reward, next_obs, done):
        self.buffer.push(obs, int(action), float(reward), next_obs, bool(done))

    def train_step(self):
        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return None
        obs, actions, rewards, next_obs, dones = batch
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.policy_net(obs_t).gather(1, actions_t)
        with torch.no_grad():
            next_q = self.target_net(next_obs_t).max(1)[0].unsqueeze(1)
            target = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = F.mse_loss(q_values, target)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # decay epsilon
        if self.epsilon > self.epsilon_final:
            self.epsilon -= (1.0 - self.epsilon_final) / max(1, self.epsilon_decay)

        return float(loss.item())

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path, map_location=None):
        self.policy_net.load_state_dict(torch.load(path, map_location=map_location))
        self.target_net.load_state_dict(self.policy_net.state_dict())