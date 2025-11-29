import os
import torch

import random
import numpy as np

# Detect distributed data parallel setup
def is_ddp():
    return 'RANK' in os.environ

def get_dist_info():
    """
    Get distributed training info (rank, local_rank, world_size).
    """
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    return rank, local_rank, world_size

# Initialize compute device
def compute_init():
    # Detects CUDA > MPS > CPU
    # Sets random seeds
    # Initializes distributed backend if needed
    pass

def autodetect_device_type():
    """
    Detect the best available device.
    """
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'

def set_seed(seed=42):
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def print0(*args, **kwargs):
    """
    Print only on rank 0 in distributed training.
    """
    if is_ddp():
        if get_dist_info()[0] == 0:
            print(*args, **kwargs)
    else:
        print(*args, **kwargs)