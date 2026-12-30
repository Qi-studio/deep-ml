import numpy as np


def merged_rank(W_V, W_O):
    """Rank of the merged value-output matrix W_V W_O, as an int."""
    return int(np.linalg.matrix_rank(W_V @ W_O))

def sigmoid(X):
    return 1 / (1 + np.exp(-X))

def silu(X):
    return X * sigmoid(X)

def head_output(S, X, W_V, W_O, kind="none", W_theta=None, eps=1e-6):
    """One head's output with the chosen operation between W_V and W_O. Shape (n, d_model)."""
    V = X @ W_V
    Y = S @ V
    if kind == "none":
        pass
    elif kind == "gate":
        Y = Y * sigmoid(X @ W_theta)
    elif kind == "value_gate":
        V = V * sigmoid(X @ W_theta)
        Y = S @ V 
    elif kind == "additive_silu":
        Y = Y + silu(X @ W_theta)
    elif kind == "additive_identity":
        Y = Y + X @ W_theta
    elif kind == "rmsnorm":
        Y = Y / np.sqrt(
            np.mean(Y ** 2, axis = -1, keepdims = True) + eps
        )
    elif kind == "silu":
        Y = silu(Y)
    else:
        raise ValueError("Unknown kind")
    return Y @ W_O