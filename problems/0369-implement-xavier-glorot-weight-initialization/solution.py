import torch
import torch.nn as nn
import math

def xavier_init(fan_in: int, fan_out: int, mode: str = 'uniform', seed: int = 42) -> dict:
    """
    Perform Xavier/Glorot weight initialization using PyTorch built-ins.

    Args:
        fan_in (int): Number of input units.
        fan_out (int): Number of output units.
        mode (str): 'uniform' or 'normal'.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Contains 'weights' (nested list), 'shape' (list), and 'param' (float).
    """
    # Your code here
    rng = torch.Generator().manual_seed(seed)
    weights = torch.empty(fan_in, fan_out, dtype = torch.float64)
    if mode not in ['uniform', "normal"]:
        raise ValueError("mode must be 'uniform' or 'normal'")
    if mode == "normal":
        # weight = rng.randn(0, rng.random(fan_in, fan_out))
        nn.init.xavier_normal_(weights, generator = rng)
        param = math.sqrt(2 / (fan_in + fan_out))
    else:
        nn.init.xavier_uniform_(weights, generator = rng)
        param = math.sqrt(6 / (fan_in + fan_out))
    return {
        "weights": weights.tolist(),
        "shape": list(weights.shape),
        "param": param
    }