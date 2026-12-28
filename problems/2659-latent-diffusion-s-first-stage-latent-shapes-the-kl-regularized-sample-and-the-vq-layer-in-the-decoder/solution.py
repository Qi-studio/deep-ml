import numpy as np


def latent_shape(H, W, f, c):
    """Return (c, H // f, W // f), or raise ValueError for an invalid factor."""
    if f <= 0 or (f & (f - 1) != 0):
        raise ValueError("f must be a power of 2")

    if H % f != 0 or W % f != 0:
        raise ValueError("f must divide by H and W")
    
    return (c, H // f, W // f)

def kl_latent(mu, logvar, eps, kl_weight=1e-6):
    """Return the sampled latent and the weighted KL regularization term."""
    std = np.exp(0.5 * logvar)
    z = mu + std * eps

    kl = 0.5 * (mu ** 2 + np.exp(logvar) - 1 - logvar)
    reg = kl_weight * kl.sum(axis = (1, 2, 3)).mean()
    return z, reg 


def vq_first_layer(z, codebook):
    """Quantize every spatial position of z to its nearest codebook row; return (z_q, idx)."""
    B, C, H, W = z.shape
    vectors = z.transpose(0, 2, 3, 1).reshape(-1, C)

    # diff = vectors[:, None, :] - codebook[None, :, :]
    # distances = np.sum(diff ** 2, axis = -1)
    distances = np.sum(vectors ** 2, axis = -1, keepdims = True) + np.sum(codebook ** 2, axis = -1)[None,:] - 2 * vectors @ codebook.T

    idx = np.argmin(distances, axis = -1)
    z_q = codebook[idx]

    z_q = z_q.reshape(B, H, W, C).transpose(0, 3, 1, 2)
    idx = idx.reshape(B, H, W)

    return z_q.astype(float), idx
