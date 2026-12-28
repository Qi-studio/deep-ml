import numpy as np


def clip_forward(I_f, T_f, W_i, W_t, t, max_scale=100.0):
    """Project, normalise, scale by min(exp(t), max_scale); return losses, accuracies and d loss / d t."""

    n = I_f.shape[0]
    
    I_e = I_f @ W_i
    T_e = T_f @ W_t

    I_e = I_e / np.linalg.norm(I_e, axis = -1, keepdims = True)
    T_e = T_e / np.linalg.norm(T_e, axis = -1, keepdims = True)

    cosines = I_e @ T_e.T
    clipped = t > np.log(max_scale)
    scale = max_scale if clipped else np.exp(t)
    logits = scale * cosines

    def log_softmax(x, axis):
        shifted = x - np.max(
            x, axis = axis, keepdims = True
        )

        return shifted - np.log(
            np.sum(
                np.exp(shifted), axis = axis, keepdims = True
            )
        )
    
    log_probs_row = log_softmax(logits, -1)
    log_probs_col = log_softmax(logits, 0)

    loss_t = -np.diag(log_probs_row).mean()
    loss_i = -np.diag(log_probs_col).mean()

    loss = (loss_t + loss_i) / 2

    labels = np.arange(n)

    acc_i2t = np.mean(
        np.argmax(logits, axis = 1) == labels
    )

    acc_t2i = np.mean(
        np.argmax(logits, axis = 0) == labels
    )

    if clipped:
        grad_t = 0.0
    else:
        p_row = np.exp(log_probs_row)
        p_col = np.exp(log_probs_col)
    
        targets = np.eye(n)
        grad_logits = (p_row + p_col - 2 * targets) / (2 * n)
        grad_t = np.sum(grad_logits * logits)
    
    return {
        "scale": round(float(scale), 4),
        "logits": np.round(logits, 4).tolist(),
        "loss_i": round(float(loss_i), 4),
        "loss_t": round(float(loss_t), 4),
        "loss": round(float(loss), 4),
        "acc_i2t": round(float(acc_i2t), 4),
        "acc_t2i": round(float(acc_t2i), 4),
        "grad_t": round(float(grad_t), 4)
    }