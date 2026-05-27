import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from configs import cdrlConfig

class C51Network(nn.Module):
    def __init__(self, input_dim, action_dim, config: cdrlConfig):
        super(C51Network, self).__init__()
        self.action_dim = action_dim
        self.n_atoms = config.n_atoms
        self.v_min = config.v_min
        self.v_max = config.v_max
        self.hidden = config.hidden_size
        
        self.fc1 = nn.Linear(input_dim, self.hidden)
        self.fc2 = nn.Linear(self.hidden, self.hidden)
        self.fc3 = nn.Linear(self.hidden, action_dim * self.n_atoms)
        self.softmax = nn.Softmax(dim=2)
        
        self.register_buffer("support", torch.linspace(self.v_min, self.v_max, self.n_atoms))

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        x = x.view(-1, self.action_dim, self.n_atoms)
        return self.softmax(x)

class cdrlAgent:
    def __init__(self, env, config: cdrlConfig):
        self.env = env
        self.cfg = config
        self.memory = deque(maxlen=self.cfg.memory_size)
        
        self.action_dim = env.action_space.n
        self.state_dim = env.observation_space.shape[0]
        
        self.epsilon = self.cfg.epsilon
        
        self.model = C51Network(self.state_dim, self.action_dim, self.cfg)
        self.target_model = C51Network(self.state_dim, self.action_dim, self.cfg)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.delta_z = (self.cfg.v_max - self.cfg.v_min) / (self.cfg.n_atoms - 1)

    def _project_distribution(self, next_dist, rewards, dones):
        batch_size = next_dist.size(0)
        n_atoms = self.cfg.n_atoms
        v_min = self.cfg.v_min
        v_max = self.cfg.v_max
        delta_z = self.delta_z
        support = self.model.support
        
        rewards = rewards.expand_as(next_dist)
        dones = dones.expand_as(next_dist)
        support = support.unsqueeze(0).expand_as(next_dist)

        Tz = rewards + (1 - dones) * self.cfg.gamma * support
        Tz = Tz.clamp(min=v_min, max=v_max)
        
        b = (Tz - v_min) / delta_z
        b = torch.clamp(b, min=0, max=n_atoms - 1)
        
        l = b.floor().long()
        u = l + 1
        
        l = l.clamp(max=n_atoms - 1)
        u = u.clamp(max=n_atoms - 1)
        
        type_b = b 
        upper_weight = type_b - l.float()
        lower_weight = 1.0 - upper_weight
        
        offset = torch.linspace(0, (batch_size - 1) * n_atoms, batch_size).long()
        offset = offset.unsqueeze(1).expand(batch_size, n_atoms).to(next_dist.device)
        
        proj_dist = torch.zeros(next_dist.size(), device=next_dist.device)
        
        proj_dist.view(-1).index_add_(0, (l + offset).view(-1), (next_dist * lower_weight).view(-1))
        proj_dist.view(-1).index_add_(0, (u + offset).view(-1), (next_dist * upper_weight).view(-1))
        
        return proj_dist

    def get_action(self, state):
        if np.random.rand() <= self.epsilon:
            return self.env.action_space.sample()
        
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.model.support.device)
        with torch.no_grad():
            dist = self.model(state_t)
            expected_returns = torch.sum(dist * self.model.support, dim=2)
            return torch.argmax(expected_returns).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train(self, done):
        if len(self.memory) < self.cfg.batch_size:
            return

        batch = random.sample(self.memory, self.cfg.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        device = self.model.support.device
        states = torch.FloatTensor(np.array(states)).to(device)
        actions = torch.LongTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(np.array(next_states)).to(device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

        with torch.no_grad():
            next_dist_all = self.target_model(next_states)
            next_expected_returns = torch.sum(next_dist_all * self.target_model.support, dim=2)
            next_actions = torch.argmax(next_expected_returns, dim=1)
            
            next_dist = next_dist_all[range(self.cfg.batch_size), next_actions]
            
            target_dist = self._project_distribution(next_dist, rewards, dones)

        dist = self.model(states)
        dist = dist[range(self.cfg.batch_size), actions]

        loss = -(target_dist * torch.log(dist + 1e-6)).sum(dim=1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.cfg.epsilon_min and done:
            self.epsilon *= self.cfg.epsilon_decay

    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())