import numpy as np


def attention_with_gate(X, W_Q, W_K, W_V, W_O, W_theta=None, position=None):
    """Causal multi-head attention with an elementwise sigmoid gate at G1..G5 (or no gate). Returns O."""
    if position not in (None, "G1", "G2", "G3", "G4", "G5"):
        raise ValueError("Unknown gate position")

    n, d_model = X.shape
    h, _, d_k = W_Q.shape

    Q, K, V = X @ W_Q, X @ W_K, X @ W_V #h, n, d_k

    if position is not None:
        score = 1 / (1 + np.exp(- (X @ W_theta))) # n, hdk

        if position != "G5":
            score = score.reshape(n, h, d_k)
            score = score.transpose(1, 0 , 2) #h, n, d_k
    
    if position == "G4":
        Q = Q * score
    elif position == "G3":
        K = K * score
    elif position == "G2":
        V= V * score
    
    logits = Q @ K.transpose(0, -1, -2) / d_k ** 0.5
    mask = np.triu(np.ones((n, n), dtype = bool), k = 1)
    logits = np.where(mask, -np.inf, logits)
    exp_logits = np.exp(logits - np.max(logits, axis = -1, keepdims = True))
    attn = exp_logits / np.sum(exp_logits, axis = -1, keepdims = True)

    Y = attn @ V 

    if position == "G1":
        Y = Y * score
    
    Y = Y.transpose(1, 0, 2)
    O = Y.reshape(n, h * d_k) @ W_O

    if position == "G5":
        O = O * score

    return O