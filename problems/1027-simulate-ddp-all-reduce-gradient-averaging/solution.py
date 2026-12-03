import numpy as np

def all_reduce_mean(worker_grads):
    """
    Simulate DDP all-reduce mean across workers.

    Args:
        worker_grads: list of length N. Each element is a list of numpy arrays
                      (gradients for each parameter on that worker).

    Returns:
        list of nested Python lists - the averaged gradients per parameter,
        rounded to 6 decimal places.
    """
    # Your code here
    N = len(worker_grads)
    if N == 0:
        return []
    P = len(worker_grads[0])
    result = []
    for j in range(P):
        grads = [np.asarray(worker_grads[i][j], dtype = np.float64) for i in range(N)]
        grads = np.stack(grads, axis = 0).mean(axis = 0)
        result.append(np.round(grads, 6).tolist())
    return result
