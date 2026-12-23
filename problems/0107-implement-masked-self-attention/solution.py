import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return X @ W_q, X @ W_k, X @ W_v

def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute masked self-attention.
    """
    # Your code here
    d_model = Q.shape[1]
    z = Q @ K.T
    z += mask

    output = torch.softmax(z/d_model ** 0.5, dim = -1) @ V
    return output
    