import torch
import torch.nn as nn


def all_reduce_grads(replicas):
    # TODO: walk matching parameters across all replicas together
    # TODO: average the gradients that exist at each position
    # TODO: write the average back into every replica, in place
    for params in zip(*[m.parameters() for m in replicas]):
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            continue
        mean_grads = torch.stack(grads, dim = 0).mean(dim = 0)

        with torch.no_grad():
            for p in params:
                if p.grad is None:
                    p.grad = mean_grads.clone()
                else:
                    p.grad.copy_(mean_grads)
