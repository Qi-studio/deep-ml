import numpy as np


def gated_attention(X, W_Q, W_K, W_V, W_O, W_theta, granularity="elementwise", shared=False):
    """Causal multi-head attention with a sigmoid gate on each head's output. Returns (O, score)."""
    if granularity not in ["elementwise", "headwise"]:
        raise ValueError("Wrong value")
    
    if shared and granularity != "elementwise":
        raise ValueError("Shared gating requires elementwise granularity")
    n, d_model = X.shape
    h, _, d_k = W_Q.shape

    Q, K, V = X @ W_Q, X @ W_K, X @ W_V #h, n, d_k

    logits = Q @ K.transpose(0, -1, -2) / d_k ** 0.5
    mask = np.triu(np.ones((n, n), dtype = bool), k = 1)
    logits = np.where(mask, -np.inf, logits)

    exp_logits = np.exp(logits - logits.max(axis = -1, keepdims =True))

    attn = exp_logits / np.sum(exp_logits, axis = -1, keepdims = True)

    Y = attn @ V
    Y = Y.transpose(1, 0, 2)

    score = 1 / (1 + np.exp(-(X @ W_theta)))

    if granularity == "elementwise":
        score = score.reshape(n, h, d_k)
        if shared:
            score = score.mean(axis = 1, keepdims = True)
            score = np.repeat(score, h, axis = 1)
        Y = Y * score
    else:
        Y = Y * score[:, :, None]
    
    output = Y.reshape(n, h * d_k) @ W_O

    return (output, score)
