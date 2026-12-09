import numpy as np


def adaln_zero_params(t_emb, c_emb, W, b):
    """Return (gamma1, beta1, alpha1, gamma2, beta2, alpha2), each of shape (B, d)."""
    condition = t_emb + c_emb
    condition /= 1 + np.exp(-condition)
    hyper_parameters = condition @ W + b
    hyper_parameters = np.split(hyper_parameters, 6, axis = -1)
    return tuple(hyper_parameters)


def dit_block(x, t_emb, c_emb, W, b, attn, mlp, eps=1e-6):
    """Run one adaLN-Zero block on x of shape (B, T, d)."""
    gamma1, beta1, alpha1, gamma2, beta2, alpha2 = adaln_zero_params(t_emb, c_emb, W, b)
    mean = np.mean(x, axis = -1, keepdims = True)
    var = ((x - mean) ** 2).mean(axis = -1, keepdims = True)
    ln = (x - mean) / (np.sqrt(var + eps))
    h = gamma1[:, None, :] * ln + beta1[:, None, :]
    modulated_h = attn(h)
    h = modulated_h * alpha1[:, None, :] + x
    mean2 = np.mean(h, axis = -1, keepdims = True)
    var2 = ((h - mean2) ** 2).mean(axis = -1, keepdims = True)
    ln2 = (h - mean2) / (np.sqrt(var2 + eps))
    modulated_h = gamma2[:, None, :] * ln2 + beta2[:, None, :]
    h2 = mlp(modulated_h)
    h += h2 * alpha2[:, None, :]

    return h

def zero_init_alpha(W, b):
    """Return copies of W and b with the alpha outputs zeroed."""
    d = W.shape[0]

    w0 = W.copy()
    b0 = b.copy()

    w0[:, 2*d:3*d] = 0
    b0[2 * d : 3 * d] = 0

    w0[:, 5*d:6*d] = 0
    b0[5 * d : 6 * d] = 0

    return w0, b0
