import torch
import torch.nn.functional as F

def qk_norm_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, temperature: float = 1.0) -> tuple:
    """
    Apply QK-Norm attention: L2-normalize queries and keys before computing
    scaled dot-product attention.
    
    Args:
        Q: Query matrix, shape (seq_len_q, d_k)
        K: Key matrix, shape (seq_len_k, d_k)
        V: Value matrix, shape (seq_len_k, d_v)
        temperature: Temperature scaling parameter (default: 1.0)
    
    Returns:
        Tuple of (attention_output, attention_weights)
    """
    q_norm = torch.sum(Q ** 2, dim = -1) ** 0.5
    k_norm = torch.sum(K ** 2, dim = -1) ** 0.5
    Q = Q / q_norm
    K = K / k_norm
    score = Q @ K.T / temperature
    max_score = torch.max(score, dim = -1).values
    score -= max_score
    score_exp = torch.exp(score)
    logit = score_exp / torch.sum(score_exp, dim = -1, keepdim = True)
    attention = logit @ V
    return (attention, logit)