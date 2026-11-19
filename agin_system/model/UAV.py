"""
Define UAV DQN model 
"""

import torch
import torch.nn as nn
import numpy as np
from network_models.Parameters import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DQN(nn.Module):
    """
    Deep Q-Network for UAV model

    Agrs:
        n_observation (int): observation vector for input
        n_action (int)     : UAV action
    
    Returns:
        the best action in each observation vector 
    """
    def __init__(self, n_observation, n_action):
        super().__init__()
        self.linear_relu_stack = nn.Sequential (
            nn.Linear(n_observation, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_action)
        )
    def forward(self, x):
        return self.linear_relu_stack(x)

def move_uav(uav_pos, action, STEP):
    """
    Action Space:
        Discrere space: the numver of possible action is finite (5)
    
    Args:
        uav_pos : uav position in tensor [(n_uavs , 2)]
        action  (int): specific number representing for action 
    
    Returns:
        uav_pos after performing action    
    """
    moved = uav_pos.clone()
    for i,a in enumerate (action):
        if a==0: moved[i][0] += STEP  # moving 1 step East 
        elif a == 1: moved[i][0] -= STEP # West
        elif a == 2: moved[i][1] += STEP # North
        elif a == 3: moved[i][1] -= STEP  # South
        else :
            pass
        moved[i][0] = torch.clip(moved[i][0],0, map_maximum_xy_axis - 1)
        moved[i][1] = torch.clip(moved[i][1],0, map_maximum_xy_axis - 1)
    return moved
