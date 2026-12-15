import numpy as np


def latent_scale(first_batch):
    """Return the standard deviation of every entry of the first batch of latents."""
    return float(np.std(first_batch))


def ldm_loss(z, sigma_hat, t, eps, alpha_bars, eps_model, cond=None):
    """Return (z_t, loss) for one evaluation of the latent diffusion objective."""
    z_scaled = z / sigma_hat

    alpha_t = np.asarray(alpha_bars)[np.asarray(t) - 1]
    alpha_t = alpha_t.reshape(-1, 1, 1, 1)

    z_t = np.sqrt(alpha_t) * z_scaled + np.sqrt(1 - alpha_t) * eps

    if cond is not None:
        if (cond.shape[0] != z.shape[0] or cond.shape[2:] != z.shape[2:]):
            raise ValueError("cond shape wrong")
        net_in = np.concatenate([z_t, cond], axis = 1)
    else:
        net_in = z_t
    eps_pred = eps_model(net_in, t)
    loss = ((eps_pred - eps)**2).sum(axis = (1, 2, 3)).mean()

    return z_t, float(loss)