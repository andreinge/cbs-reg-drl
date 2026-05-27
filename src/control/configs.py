class sokConfig:
    def __init__(self):
        self.state_dim = 8
        self.action_dim = 4
        self.hidden_size = 128
        
        self.lr = 1e-3
        self.gamma = 0.99
        self.batch_size = 32
        self.memory_size = 100000
        
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = self.epsilon_min**(1 / 100)
        
        # support and projection params
        self.n_atoms = 51
        self.v_min = -100 
        self.v_max = 100
        self.alpha = 3

class cdrlConfig(sokConfig):
    def __init__(self):
        super().__init__()