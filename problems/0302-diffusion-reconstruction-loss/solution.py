import torch
import torch.nn.functional as F

def diffusion_loss(x_0: torch.Tensor, t: int, beta_start: float, beta_end: float, num_timesteps: int, noise: torch.Tensor, predicted_noise: torch.Tensor) -> float:
    """
    Compute the reconstruction loss for diffusion model training.
    
    Args:
        x_0: Original input data (torch.Tensor)
        t: Timestep (1-indexed, from 1 to num_timesteps)
        beta_start: Starting value of linear beta schedule
        beta_end: Ending value of linear beta schedule
        num_timesteps: Total number of diffusion timesteps
        noise: True noise tensor (same shape as x_0)
        predicted_noise: Model's predicted noise (same shape as x_0)
    
    Returns:
        Mean squared error loss (float)
    """
    betas = torch.linspace(beta_start, beta_end, num_timesteps)
    alphas = 1- betas
    alpha_bars = torch.cumprod(alphas, dim = 0)
    sqrt_alpha_bars = torch.sqrt(alpha_bars)
    sqrt_one_minus_alpha_bars = torch.sqrt(1 - alpha_bars)

    sqrt_alpha_bar_t = sqrt_alpha_bars[t - 1]
    sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alpha_bars[t - 1]
    x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    x_0_predicted = (x_t - sqrt_one_minus_alpha_bar_t * predicted_noise) / sqrt_alpha_bar_t

    loss = F.mse_loss(x_0, x_0_predicted, reduction = "mean")

    return loss.round(decimals = 4).item()