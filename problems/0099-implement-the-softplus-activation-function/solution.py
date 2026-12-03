import torch
import torch.nn.functional as F

def softplus(x: float) -> torch.Tensor:
    """
    Compute the softplus activation function using PyTorch.

    Args:
        x: Input value

    Returns:
        The softplus value: log(1 + e^x) as a torch.Tensor
    """
    # Your code here
    x = torch.as_tensor(x, dtype = torch.float64)
    # value = torch.log(1 + torch.exp(x))
    value = torch.clamp(x, 0) + torch.log1p(torch.exp(-torch.abs(x)))
    return torch.round(value * 1e4) / 1e4