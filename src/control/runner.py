import gymnasium as gym
import torch
import numpy as np
import os
import csv
from configs import cdrlConfig, sokConfig
from cdrl import cdrlAgent
from sok import sokAgent
from tqdm import tqdm

TOTAL_EPISODES = 300
EXPERIMENTS = 100
EVAL_INTERVAL = 10
DATA_DIR = 'tmp'


def run_experiment(algo_name, exp_idx, TAG):    
    # choice of algorithm
    dummy_env = gym.make("LunarLander-v3")
    if algo_name == "SOK":
        cfg = sokConfig()
        agent = sokAgent(dummy_env, cfg)
    else:
        cfg = cdrlConfig()
        agent = cdrlAgent(dummy_env, cfg)
    dummy_env.close()

    train_file = open(f"{DATA_DIR}/train_results_{algo_name}_{TAG}.csv", "a", newline='')
    test_file = open(f"{DATA_DIR}/test_results_{algo_name}_{TAG}.csv", "a", newline='')
    
    train_writer = csv.writer(train_file)
    test_writer = csv.writer(test_file)
    
    pbar = tqdm(total=TOTAL_EPISODES,desc=f"[Exp {0}] Ep {0}: Train={0:.1f}")
    for e in range(TOTAL_EPISODES):
        env = gym.make("LunarLander-v3")
        if algo_name == "SOK":
            # different choices of annealing
            #agent.alpha = 4.0 - 3.0 * (e / max(1, TOTAL_EPISODES - 1))
            #agent.alpha = 3 - 2*1/(1 + np.exp(-(e - 200)))
            agent.alpha = 1.0 + (3.0 - 1.0) * np.exp(-0.0025*e)
        else:
            agent.alpha = 0.0
            
        state, _ = env.reset()
        done = False
        total_reward = 0
        episode_length = 0
        while not done:
            action = agent.get_action(state)
            next_state, reward, done, truncated, _ = env.step(action)

            # perturbation of the environment
            reward = reward + np.random.randn()
            done = done or truncated
            
            agent.remember(state, action, reward, next_state, done)
            agent.train(done)
            
            state = next_state
            total_reward += reward
            episode_length += 1 
            
        agent.update_target()
        env.close()

        train_writer.writerow([e, total_reward, algo_name, exp_idx, "train", agent.alpha, episode_length])
        train_file.flush()

        if e % EVAL_INTERVAL == 0:
            eval_returns = []
            test_env = gym.make("LunarLander-v3")
            eval_state, _ = test_env.reset()
            
            eval_done = False
            eval_ret = 0
            episode_length = 0
            while not eval_done:
                state_t = torch.FloatTensor(eval_state).unsqueeze(0).to(agent.model.support.device)
                with torch.no_grad():
                    dist = agent.model(state_t)
                    q = (dist * agent.model.support).sum(2)
                    action = q.argmax(1).item()
                
                next_s, r, d, t, _ = test_env.step(action)
                # perturbation of the environment
                r = r + np.random.randn()
                eval_done = d or t
                eval_state = next_s
                eval_ret += r
                episode_length += 1
            
            eval_returns.append(eval_ret)
            test_writer.writerow([e, eval_ret, algo_name, exp_idx, "test", agent.alpha, episode_length])
            test_file.flush()
            test_env.close()
        
        pbar.set_description(desc=f"[{algo_name} Exp {exp_idx}] Ep {e}: Train={total_reward:.1f}")
        pbar.update(1)

    train_file.close()
    test_file.close()

if __name__ == "__main__":
    algorithms = ["SOK", "CDRL"]
    TAG = "run1"
    for algo in algorithms:
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)

        with open(f"{DATA_DIR}/train_results_{algo}_{TAG}.csv", "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "return", "algorithm", "exp_idx", "wind", "turbulence", "type", "alpha"])

        with open(f"{DATA_DIR}/test_results_{algo}_{TAG}.csv", "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "return", "algorithm", "exp_idx", "wind", "turbulence", "eval_run_idx", "type", "alpha"])
        for exp in range(EXPERIMENTS):
            run_experiment(algo, exp, TAG)