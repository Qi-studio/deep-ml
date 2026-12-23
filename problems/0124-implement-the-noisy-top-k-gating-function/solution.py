import torch

def noisy_topk_gating(
    X: torch.Tensor,
    W_g: torch.Tensor,
    W_noise: torch.Tensor,
    N: torch.Tensor,
    k: int
) -> torch.Tensor:
    """
    Args:
        X: Input data, shape (batch_size, features)
        W_g: Gating weight matrix, shape (features, num_experts)
        W_noise: Noise weight matrix, shape (features, num_experts)
        N: Noise samples, shape (batch_size, num_experts)
        k: Number of experts to keep per example
    Returns:
        Gating probabilities, shape (batch_size, num_experts)
    """
    # Your code here
    temp = X @ W_noise
    H = X @ W_g + N * (torch.clamp(temp, min = 0) + torch.log1p(torch.exp(-torch.abs(temp))))
    topk_values, topk_indices = torch.topk(H, k, dim = -1)
    masked_H = torch.full_like(H, float('-inf'))
    masked_H.scatter_(1, topk_indices, topk_values)
    return torch.softmax(masked_H, dim = -1)