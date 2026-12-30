import numpy as np


def fixed_log_softmax(z):
    """Paper eq. 5 per row of z (N, K): shift the argmax to 0, m = -LSE over the other entries,
    logsoftmax_k = z~_k - softplus(-m). Returns a float64 array (N, K)."""
    z = np.asarray(z, dtype = np.float64)
    N, k = z.shape

    idx = np.argmax(z, axis = -1)
    shifted = z - np.max(z, axis = -1, keepdims = True)
    others = shifted.copy()
    others[np.arange(N), idx] = -np.inf

    log_rest = np.logaddexp.reduce(others, axis = -1, keepdims = True)
    normalizer = np.logaddexp(0.0, log_rest)
    return shifted - normalizer


def fixed_softmax(z):
    """exp of fixed_log_softmax(z), shape (N, K)."""
    return np.exp(fixed_log_softmax(z))
