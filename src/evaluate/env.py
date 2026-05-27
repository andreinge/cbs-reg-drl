"""
Windy bridge environment
"""
from typing import Optional, Union
import numpy as np
import gymnasium as gym 
from gymnasium import logger, spaces

class WindyBridge(gym.Env[np.ndarray, Union[int, np.ndarray]]):
    def __init__(self, render_mode: Optional[str] = None):

        self.width = 10
        self.height = 4
        self.start = (0, 1) 
        self.end = (self.width-1, 1) 

        self.action_space = spaces.Discrete(3) 
        
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0]), 
            high=np.array([float(self.width), float(self.height + 1)]), 
            dtype=np.float64
        )

        # Env params
        self.wind_param = 0.1
        self.is_right = False
        self.max_steps = 30
        self.steps = 0
        self.is_top = False 
        self.is_bottom = False
        self.total_reward = 0

        # rendering
        self.render_mode = render_mode
        self.screen_width = 600
        self.screen_height = 400
        self.screen = None
        self.clock = None
        self.isopen = True
        self.fps = 0


        self.ACTION_MAP = {
            0: "right",
            1: "up",
            2: "down",
        }

        self.reset()

    def step(self, action):
        err_msg = f"{action!r} ({type(action)}) invalid"
        assert self.action_space.contains(action), err_msg
        assert self.state is not None, 'Call reset before using step method.'
        terminated = False
        self.wind_activated = False
        
        # step reward
        reward = -1.0

        if np.random.rand() < self.wind_param:
            self.wind_activated = True
            action = 2
        
        if action == 0:  # going right
            if self.state[0] != self.width - 1:
                self.state = (self.state[0] + 1, self.state[1])
            if self.state[1] == 0:
                self.off_bridge = True
                terminated = True
        elif action == 1:  # going up
            if self.state[1] != self.height - 1:  # cannot go off bounds
                self.state = (self.state[0], self.state[1] + 1)
        elif action == 2:  # going down
            if self.state[1] != 0:
                self.state = (self.state[0], self.state[1] - 1)
            if self.state[1] == 0:
                self.off_bridge = True
                terminated = True
        else:
            pass
        
        if self.state[0] == self.width - 1:
            self.is_right = True 

        if self.state[1] == self.height - 1: 
            self.is_top = True
        else: 
            self.is_top = False  
            
        if self.state[1] == 0:
            self.is_bottom = True 
        else:
            self.is_bottom = False 

        if self.state == self.end:
            terminated = True

        self.steps += 1
        if self.steps == self.max_steps:
            terminated = True
        
        if terminated:
            # fall of the brdige
            if self.off_bridge:
                reward = -10 + np.random.randn()
            # max steps reached
            elif self.steps == self.max_steps:
                reward = -1.0       
            # terminal goal state
            else:
                reward = np.random.randn() + 25
        self.total_reward += reward
        return np.array(self.state, dtype=np.float32), reward, terminated, False, {}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        super().reset(seed=seed)
        self.state = self.start
        self.off_bridge = False
        self.total_reward = 0
        self.steps = 0
        self.wind_param = 0.1
        return np.array(self.state, dtype=np.float32), {}