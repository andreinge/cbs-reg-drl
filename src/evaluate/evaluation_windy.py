import numpy as np
import torch
import math
import os
import json
import shutil
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
from env import WindyBridge
from plot_dist import generate_plot

class TabularCDRLEvaluator:
    def __init__(self, env, n_atoms=61, v_min=-30, v_max=30, gamma=0.99, alpha=0.1, k=2):
        self.env = env
        self.n_atoms = n_atoms
        self.v_min = v_min  
        self.v_max = v_max
        self.gamma = gamma
        self.alpha = alpha
        self.k = k 
        self.support = torch.linspace(v_min, v_max, n_atoms)
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        
        # initialize the distributions as N(0,5)
        sigma = 5.0  
        gauss = torch.exp(-0.5 * ((self.support - 0) / sigma)**2)
        gauss = gauss / gauss.sum()
        self.table = gauss.view(1, 1, 1, n_atoms).expand(
            env.width, env.height, env.action_space.n, n_atoms
        ).clone()

    def state_to_idx(self, state):
        return int(state[0]), int(state[1])

    def get_dist(self, state, action):
        x, y = self.state_to_idx(state)
        return self.table[x, y, action]

    def _kernel(self, t):
        k = self.k
        m = 2 * k
        val = torch.zeros_like(t)
        inv_fact = 1.0 / math.factorial(m - 1)
        for j in range(m + 1):
            binom = math.comb(m, j)
            term = t - j + (m / 2.0)
            term_pow = torch.relu(term).pow(m - 1)
            sign = (-1)**j
            val += sign * binom * term_pow  
        return val * inv_fact

    def _project_distribution(self, next_dist, reward, done):
        Tz = reward + (1 - done) * self.gamma * self.support
        Tz = Tz.clamp(min=self.v_min, max=self.v_max)
        b = (Tz - self.v_min) / self.delta_z
        l = b.floor()
        
        proj_dist = torch.zeros_like(self.support)
        kernel_offsets = torch.arange(-self.k, self.k + 2)

        for offset in kernel_offsets:
            target_atom_idx = l + offset
            t = target_atom_idx - b 
            weight = self._kernel(t)
            valid_mask = (target_atom_idx >= 0) & (target_atom_idx < self.n_atoms)
            
            if valid_mask.any():
                valid_idx = target_atom_idx[valid_mask].long()
                mass = (next_dist * weight)[valid_mask]
                proj_dist.index_add_(0, valid_idx, mass)

        return proj_dist / (proj_dist.sum() + 1e-8)

    def update(self, state, action, reward, next_state, done, next_action):
        with torch.no_grad():
            x, y = self.state_to_idx(state)
            current_dist = self.table[x, y, action]

            if not done:
                xn, yn = self.state_to_idx(next_state)
                next_dist = self.table[xn, yn, next_action]
            else:
                next_dist = torch.zeros_like(self.support)
                next_dist[self.n_atoms // 2] = 1.0

            proj_dist = self._project_distribution(next_dist, reward, done)

            new_dist = current_dist + self.alpha * (proj_dist - current_dist)
            new_dist = new_dist.clamp(min=0)
            self.table[x, y, action] = new_dist / new_dist.sum()

def policy_risky(state):
    return 0 

def get_exact_gmm(x, gamma=0.99, bin_width=1.0):
    x = np.asarray(x, dtype=np.float64)
    pdf = np.zeros_like(x)
    
    for k in range(1, 10):
        weight = 0.1 * (0.9 ** (k - 1))
        mean_vals = [-1.0 * (gamma ** i) for i in range(k - 1)]
        mean = sum(mean_vals) if mean_vals else 0.0
        mean -= 10.0 * (gamma ** (k - 1))
        std = max(gamma ** (k - 1), 1e-8)
        component = weight * (1.0 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)
        pdf += component
        
    weight = 0.9 ** 9
    
    mean_vals_final = [-1.0 * (gamma ** i) for i in range(8)]
    mean_final = sum(mean_vals_final) if mean_vals_final else 0.0
    mean_final += 25.0 * (gamma ** 8)
    
    std_final = max(gamma ** 8, 1e-8)
    
    component_final = weight * (1.0 / (std_final * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean_final) / std_final) ** 2)
    pdf += component_final
    
    return pdf * bin_width

if __name__ == "__main__":
    folder = 'tmp'
    if os.path.exists('tmp'):
        shutil.rmtree('tmp')
    os.makedirs(folder)

    env = WindyBridge()
    
    N_ATOMS = 61
    V_MIN = -30
    V_MAX = 30
    EPISODES = 1000
    PLOT_INTERVAL = 100
    Y_LIMIT = 0.18 # used for plotting

    # agent for the smoothing operator $k=4$
    agentSOK = TabularCDRLEvaluator(env, N_ATOMS, V_MIN, V_MAX, k=4)

    # agent for the standard projection operator
    agentCDRL = TabularCDRLEvaluator(env, N_ATOMS, V_MIN, V_MAX, k=1)
    
    delta_z = (V_MAX - V_MIN) / (N_ATOMS - 1)
    
    #exact_dist = get_exact_gmm(agentSOK.support, agentSOK.gamma, bin_width=delta_z)
    x = np.linspace(V_MIN, V_MAX, 1000)
    exact_dist = get_exact_gmm(x, gamma=agentSOK.gamma, bin_width=delta_z)
    
    for e in range(EPISODES):
        state, _ = env.reset()
        done = False

        while not done:
            action = policy_risky(state)
            next_state, reward, done, _, _ = env.step(action)
            next_action = policy_risky(next_state) if not done else 0
            
            # using the same data for both methods for clear comparison
            agentSOK.update(state, action, reward, next_state, done, next_action)
            agentCDRL.update(state, action, reward, next_state, done, next_action)
            
            state = next_state

        if e % PLOT_INTERVAL == 0:
            start_state = (0, 1)
            support = agentSOK.support.numpy()
            
            distSOK = agentSOK.get_dist(start_state, 0).numpy() 
            distCDRL = agentCDRL.get_dist(start_state, 0).numpy() 
            
            meanSOK = np.sum(distSOK * support)
            meanCDRL = np.sum(distCDRL * support)
            meanExact = np.sum(exact_dist * x) / np.sum(exact_dist)
            
            plot_data = {
                "episode": e,
                "support": support.tolist(),
                "distSOK": distSOK.tolist(),
                "distCDRL": distCDRL.tolist(),
                "x": x.tolist(),
                "exact_dist": exact_dist.tolist(),
                "meanSOK": float(meanSOK),
                "meanCDRL": float(meanCDRL),
                "meanExact": float(meanExact),
                "width": float(support[1] - support[0])
            }
            
            json_path = os.path.join(folder, f"data_{e}.json")
            with open(json_path, "w") as f:
                json.dump(plot_data, f)

            print(f"Episode {e}: Saved data_{e}.json")
            generate_plot(e)