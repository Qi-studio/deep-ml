import torch

def batch_normalization(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, epsilon: float = 1e-5) -> torch.Tensor:
    """Perform Batch Normalization on a 4D tensor in BCHW format."""
    mean = torch.mean(X, dim = (0, 2, 3), keepdim = True)
    variance = torch.var(X, dim = (0, 2, 3), keepdim = True, correction = 0)

    # normalize
    X_normalized = (X - mean) / torch.sqrt(variance + epsilon)
    y = gamma.reshape(1, -1, 1, 1) * X_normalized + beta.reshape(1, -1, 1, 1)
    return y