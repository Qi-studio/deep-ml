import torch

def instance_normalization(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, epsilon: float = 1e-5) -> torch.Tensor:
    """
    Perform Instance Normalization over a 4D tensor X of shape (B, C, H, W).
    gamma: scale parameter of shape (C,)
    beta: shift parameter of shape (C,)
    epsilon: small value for numerical stability
    Returns: normalized tensor of same shape as X
    """
    mean = torch.mean(X, dim = (2, 3), keepdim = True)
    var = torch.var(X, dim = (2, 3), keepdim = True, correction = 0)
    normalized = (X - mean) / (torch.sqrt(var + epsilon))
    return gamma.view(1, -1, 1, 1) * normalized + beta.view(1, -1, 1, 1)