import torch

def ddpm_reverse_step(x_t: torch.Tensor, predicted_noise: torch.Tensor, t: int,
                     betas: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
    """
    Perform a single reverse (denoising) step of the DDPM sampling process.
    
    Args:
        x_t: Noisy sample at timestep t, shape (D,)
        predicted_noise: Model's noise prediction, shape (D,)
        t: Current timestep (1-indexed)
        betas: Noise schedule tensor, shape (T,)
        noise: Optional noise tensor for stochastic component, shape (D,)
    
    Returns:
        Denoised sample x_{t-1}, shape (D,)
    """
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim = 0)

    beta_t = betas[t - 1]
    alpha_t = alphas[t - 1]
    alpha_bar_t = alpha_bars[t - 1]

    mean = (
        x_t - beta_t / torch.sqrt(1 - alpha_bar_t) * predicted_noise
    ) / torch.sqrt(alpha_t)

    if t == 1:
        return mean
    else:
        return mean + torch.sqrt(beta_t) * noise