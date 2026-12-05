import torch

def prune_attention_heads_pytorch(
    attention_weights: torch.Tensor,
    head_importance_scores: torch.Tensor,
    pruning_ratio: float
) -> tuple[torch.Tensor, list[int]]:
    """
    Prune attention heads using PyTorch.
    
    Args:
        attention_weights: Shape (num_heads, seq_len, seq_len)
        head_importance_scores: Shape (num_heads,)
        pruning_ratio: Fraction to prune (0.0 to 1.0)
    
    Returns:
        Tuple of (pruned_attention_weights, kept_head_indices)
    """
    # Your code here
    num_heads = attention_weights.shape[0]
    num_heads_kept = int(num_heads * (1 - pruning_ratio))
    order_indices = torch.argsort(-head_importance_scores)
    kept_head_indices = order_indices[:num_heads_kept]
    kept_head_indices = torch.sort(kept_head_indices).values
    pruned_attention_weights = attention_weights[kept_head_indices]
    return (pruned_attention_weights, kept_head_indices.tolist())