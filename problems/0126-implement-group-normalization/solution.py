import torch

def group_normalization(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, num_groups: int, epsilon: float = 1e-5) -> torch.Tensor:
    """
    Perform Group Normalization on a 4D input tensor.
    
    Args:
        X: torch tensor of shape (B, C, H, W), input data
        gamma: torch tensor of shape (1, C, 1, 1), scale parameter
        beta: torch tensor of shape (1, C, 1, 1), shift parameter
        num_groups: number of groups for normalization
        epsilon: small constant to avoid division by zero
    
    Returns:
        norm_X: torch tensor of shape (B, C, H, W), normalized output
    """
    C = X.shape[1]
    if C % num_groups:
        raise ValueError("num groups need to be divisible by the group channels")

    group_size = C // num_groups
    groups_x = X.split(group_size, dim = 1)
    groups_gamma = gamma.split(group_size, dim = 1)
    groups_beta = beta.split(group_size, dim = 1)
    groups_output = [normalization(x_, gamma_, beta_, epsilon) for x_, gamma_, beta_ in zip(groups_x, groups_gamma, groups_beta)]
    return torch.cat(groups_output, dim = 1)

def normalization(X, gamma, beta, epsilon):
    mean = X.mean(dim = (1, 2, 3), keepdim = True)
    var = X.var(dim = (1, 2 ,3), keepdim = True, correction = 0)
    normalized_x = (X - mean) / torch.sqrt(var + epsilon)
    output = gamma * normalized_x + beta
    return output

