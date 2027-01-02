import torch

def top_p_sampling(logits: list[float], p: float) -> torch.Tensor:
    """
    Apply top-p (nucleus) sampling to filter a probability distribution.
    
    Args:
        logits: Raw unnormalized scores for each token
        p: Cumulative probability threshold (0 < p <= 1)
    
    Returns:
        Filtered and renormalized probability distribution as a torch.Tensor
    """
    logits = torch.as_tensor(logits, dtype = torch.float64)
    probs = torch.softmax(logits, dim = -1)

    sorted_probs, sorted_index = torch.sort(probs, descending = True, dim = -1, stable = True)

    cummulative_probs = torch.cumsum(sorted_probs, dim = -1)
    keep = (cummulative_probs - sorted_probs) < p

    filtered_probs = torch.zeros_like(probs)
    filtered_probs[sorted_index[keep]] = sorted_probs[keep]

    filtered_probs = filtered_probs / filtered_probs.sum(dim = -1, keepdim = True)

    return filtered_probs