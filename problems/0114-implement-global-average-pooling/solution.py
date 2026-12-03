import torch

def global_avg_pool(x: torch.Tensor) -> torch.Tensor:
    """
    Performs Global Average Pooling on a 3D tensor representing feature maps.
    
    Args:
        x: Input tensor of shape (height, width, channels)
    
    Returns:
        1D tensor of shape (channels,) with average values per channel
    """
    channel_size = x.shape[-1]
    x = x.reshape(-1, channel_size)
    pooling = x.mean(dim = 0)
    return pooling