import torch

def clip_grad_norm(parameters, max_norm: float) -> float:
    # TODO: compute total grad norm, scale in-place if it exceeds max_norm, return original norm
    grads = [param.grad for param in parameters if param.grad is not None]
    if not grads:
        return 0.0
    grad_norms = [g.detach().norm(p=2) for g in grads] #torch.sqrt(torch.sum(flattened_parameters ** 2))
    total_norm = torch.stack(grad_norms).norm(p=2).item()
    scale = min(1, max_norm / total_norm)
    with torch.no_grad():
        for grad in grads:
            grad.mul_(scale)

    return total_norm