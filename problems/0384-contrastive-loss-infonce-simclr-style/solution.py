import torch
import torch.nn.functional as F
def contrastive_loss(embeddings: torch.Tensor, temperature: float) -> float:
    """
    Compute the NT-Xent (SimCLR-style) contrastive loss.
    
    Args:
        embeddings: Tensor of shape (2N, d) where consecutive pairs
                    (2i, 2i+1) are positive pairs.
        temperature: Temperature scaling parameter (tau > 0).
    
    Returns:
        The mean contrastive loss as a float.
    """
    z = torch.as_tensor(embeddings, dtype = torch.float64)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[0] % 2 != 0:
        raise ValueError("wrong input embedding")
    
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    
    z = F.normalize(z, p = 2, dim = -1)
    logits = z @ z.T / temperature

    M = z.shape[0]
    self_mask = torch.eye(M, dtype = torch.bool, device = z.device)
    logits = logits.masked_fill(self_mask, -torch.inf)

    positive_indices = torch.arange(M) ^ 1
    positive_logits = logits[torch.arange(M), positive_indices]

    log_denominator = torch.logsumexp(logits, dim = -1)
    loss = log_denominator - positive_logits
    return loss.mean().item()