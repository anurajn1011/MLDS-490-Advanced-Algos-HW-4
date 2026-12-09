'''
model.py

Contains the pytorch class for the model. will take in argument for the activation function as well, a string. 
'''

import numpy as np
import torch
import torch.nn as nn

activation_funcs = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}

class MLP(nn.Module):
    """Neural network for FMNIST dataset. Only looking at the 10 digits."""
    def __init__(self, input_dim=28*28, hidden_dim=128, output_dim=10, activation="relu"):
        super().__init__()
        
        activation_function = activation_funcs[activation]()
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            activation_function,
            nn.Linear(hidden_dim, hidden_dim),
            activation_function,
            # nn.Linear(hidden_dim, hidden_dim),
            # activation_function,
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        '''The forward pass.'''
        return self.fc(x)

def pre_process(x):
    """Linearize the image."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 28 * 28)
    assert x.min() >= 0.0 and x.max() <= 1.0, "unexpected pixel range"
    return 1.0 - x