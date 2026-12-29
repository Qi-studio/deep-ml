import numpy as np


def mixtral_moe(x, W_g, W1, W2, W3, k=2):
    """Return (y, chosen, counts) for a top-k sparse MoE layer with SwiGLU experts."""
    T, d = x.shape
    n = W_g.shape[1]
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")
    logits = x @ W_g
    chosen = np.argsort(
        -logits, axis = -1, kind = "stable"
    )[:, :k]
    top_logits = np.take_along_axis(
        logits, chosen, axis = -1
    )
    exp_logits = np.exp(
        top_logits - top_logits.max(axis = -1, keepdims = True)
    )
    weights = exp_logits / np.sum(exp_logits, axis = -1, keepdims = True)
    
    y = np.zeros((T, d), dtype = float)
    counts = [0] * n

    for i in range(n):
        token_idx, slot_idx = np.where(chosen == i)

        counts[i] = len(token_idx)

        if counts[i] == 0:
            continue
        
        x_i = x[token_idx] #T_i, d

        a = x_i @ W1[i]
        b = x_i @ W3[i]

        silu = a / ( 1+ np.exp(-a))
        expert_output = (silu * b) @ W2[i]

        w_i = weights[token_idx, slot_idx]

        y[token_idx] += w_i[:, None] * expert_output
    
    return y, chosen.tolist(), counts
    
