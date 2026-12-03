import torch
import torch.nn.functional as F
from typing import Tuple
import math

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Query, Key, and Value matrices.

    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)

    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    W = torch.concat([W_q, W_k, W_v], dim = -1)
    qkv = X @ W
    Q, K, V = qkv.chunk(3, dim = -1)
    return Q, K, V

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)

    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    score = Q @ K.transpose(-1, -2) / math.sqrt(K.shape[-1])
    max_score = torch.max(score, dim = -1, keepdim = True).values
    score -= max_score
    prob = torch.exp(score) / torch.sum(torch.exp(score), dim = -1, keepdim = True)
    score = prob @ V
    return score

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, n_heads: int) -> torch.Tensor:
    """
    Compute multi-head attention.

    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads

    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    seq_len = Q.shape[0]
    d_model = Q.shape[1]
    Q, K, V = Q.reshape(seq_len, n_heads, d_model // n_heads), K.reshape(seq_len, n_heads, d_model // n_heads), V.reshape(seq_len, n_heads, d_model // n_heads)
    attention_score = self_attention(Q.transpose(0, 1), K.transpose(0, 1), V.transpose(0, 1))
    return attention_score.transpose(0, 1).reshape(seq_len, -1)