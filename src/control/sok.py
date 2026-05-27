import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
from collections import deque
from configs import sokConfig

class C51Network(nn.Module):
    def __init__(self, input_dim, action_dim, config: sokConfig):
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

class sokAgent:
    def __init__(self, env, config: sokConfig):
        self.env = env
        self.cfg = config
        self.memory = deque(maxlen=self.cfg.memory_size)
        self.action_dim = env.action_space.n
        self.state_dim = env.observation_space.shape[0]
        
        self.epsilon = self.cfg.epsilon
        self.alpha = self.cfg.alpha
        
        self.model = C51Network(self.state_dim, self.action_dim, self.cfg)
        self.target_model = C51Network(self.state_dim, self.action_dim, self.cfg)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.delta_z = (self.cfg.v_max - self.cfg.v_min) / (self.cfg.n_atoms - 1)
    
    def _kernel(self, t, k):
        m = 2 * k
        j = torch.arange(m + 1, device=t.device, dtype=torch.float32)
        
        t_expanded = t.unsqueeze(-1) 
        j_expanded = j.view(1, 1, -1)
        
        binom = torch.tensor([math.comb(m, int(x)) for x in j], device=t.device)
        sign = (-1) ** j
        inv_fact = 1.0 / math.factorial(m - 1)
        
        term = t_expanded - j_expanded + (m / 2.0)
        term_pow = torch.relu(term).pow(m - 1)
        
        val = torch.sum(sign * binom * term_pow, dim=-1)
        return val * inv_fact

    def _project_with_k(self, next_dist, rewards, dones, k):
        batch_size = next_dist.size(0)
        n_atoms = self.cfg.n_atoms
        v_min = self.cfg.v_min
        v_max = self.cfg.v_max
        delta_z = self.delta_z
        device = next_dist.device

        Tz = rewards + (1 - dones) * self.cfg.gamma * self.model.support.unsqueeze(0)
        Tz = Tz.clamp(min=v_min, max=v_max)
        b = (Tz - v_min) / delta_z
        l = b.floor().long() 
        kernel_offsets = torch.arange(-k, k + 2, device=device).view(1, 1, -1)
        target_atom_idx = l.unsqueeze(-1) + kernel_offsets
        t = target_atom_idx.float() - b.unsqueeze(-1)
        weight = self._kernel(t, k)
        mass = next_dist.unsqueeze(-1) * weight
        
        valid_mask = (target_atom_idx >= 0) & (target_atom_idx < n_atoms)
        batch_offset = torch.arange(0, batch_size * n_atoms, n_atoms, device=device).view(batch_size, 1, 1)
        flat_final_idx = (batch_offset + target_atom_idx).flatten()
        flat_mass = mass.flatten()
        flat_valid_mask = valid_mask.flatten()
        valid_idx = flat_final_idx[flat_valid_mask]
        valid_mass = flat_mass[flat_valid_mask]
        proj_dist_flat = torch.zeros(batch_size * n_atoms, device=device)
        proj_dist_flat.index_add_(0, valid_idx, valid_mass)
        
        proj_dist = proj_dist_flat.view(batch_size, n_atoms)

        return proj_dist / (proj_dist.sum(dim=1, keepdim=True) + 1e-8)

    def _project_with_k_slow(self, next_dist, rewards, dones, k):
        batch_size = next_dist.size(0)
        n_atoms = self.cfg.n_atoms
        v_min = self.cfg.v_min
        v_max = self.cfg.v_max
        delta_z = self.delta_z

        Tz = rewards + (1 - dones) * self.cfg.gamma * self.model.support.unsqueeze(0)
        Tz = Tz.clamp(min=v_min, max=v_max)
        b = (Tz - v_min) / delta_z
        l = b.floor().long()
        
        kernel_offsets = torch.arange(-k, k + 2, device=next_dist.device)
        batch_offset = torch.arange(0, batch_size * n_atoms, n_atoms, device=next_dist.device).unsqueeze(1).expand(batch_size, n_atoms).reshape(-1)

        proj_dist = torch.zeros(next_dist.size(), device=next_dist.device)

        for offset in kernel_offsets:
            target_atom_idx = l + offset
            t = target_atom_idx.float() - b 
            
            weight = self._kernel(t, k)
            valid_mask = (target_atom_idx >= 0) & (target_atom_idx < n_atoms)
            
            target_atom_flat = target_atom_idx.reshape(-1)
            weight_flat = weight.reshape(-1)
            next_dist_flat = next_dist.reshape(-1)
            valid_mask_flat = valid_mask.reshape(-1)

            final_idx = batch_offset + target_atom_flat
            
            if valid_mask_flat.any():
                proj_dist.view(-1).index_add_(0, final_idx[valid_mask_flat], next_dist_flat[valid_mask_flat] * weight_flat[valid_mask_flat])

        return proj_dist / (proj_dist.sum(dim=1, keepdim=True) + 1e-8)

    def _project_distribution(self, next_dist, rewards, dones):
        k_floor = math.floor(self.alpha)
        k_ceil = math.ceil(self.alpha)
        frac = self.alpha - k_floor
        
        if k_floor == k_ceil:
            return self._project_with_k(next_dist, rewards, dones, int(k_floor))
            
        dist_floor = self._project_with_k(next_dist, rewards, dones, int(k_floor))
        dist_ceil = self._project_with_k(next_dist, rewards, dones, int(k_ceil))
        
        return (1.0 - frac) * dist_floor + frac * dist_ceil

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