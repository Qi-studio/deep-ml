import torch
import math

def kv_cache_attention_step(x_new: torch.Tensor, W_Q: torch.Tensor, W_K: torch.Tensor, W_V: torch.Tensor, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) of tensors or None if first step
    
    Returns:
        Tuple (output, updated_cache) where output is shape (d_v,)
        and updated_cache is (K_new, V_new)
    """
    Q, K, V = x_new @ W_Q, x_new @ W_K, x_new @ W_V

    if cache is None:
        K_all = K.unsqueeze(0)
        V_all = V.unsqueeze(0)
    else:
        K_cache, V_cache = cache
        K_all = torch.concat([K_cache, K.unsqueeze(0)], dim = 0)
        V_all = torch.concat([V_cache, V.unsqueeze(0)], dim = 0)

    scores = (Q @ K_all.T) / math.sqrt(W_K.shape[-1])

    score_max = torch.max(scores, dim = -1, keepdim = True).values
    score_exp = torch.exp(scores - score_max)
    scores = score_exp / torch.sum(score_exp, dim = -1, keepdim = True)
    scores = scores @ V_all
    return (scores, (K_all, V_all))
