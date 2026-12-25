import torch

@torch.no_grad()
def muonclip_qk_clip(W_q: torch.Tensor, W_k: torch.Tensor, x: torch.Tensor, t: float, alpha: float = 0.5, eps: float = 1e-7):
    """PyTorch version of MuonClip qk-clip (no grad). Returns (W_q_new, W_k_new, clipped, max_post)."""
    # compute q, k, scores; rescale if needed; round outputs
    d_k = W_q.shape[0]
    Q, K = x @ W_q.T, x @ W_k.T
    pre_clip_qk = Q @ K.transpose(-1, -2) / d_k ** 0.5
    max_score = torch.max(pre_clip_qk)
    theta = torch.clamp(t / max_score, max = 1)
    clipped = True if t < max_score else False
    scale_q = theta ** alpha
    scale_k = theta ** ( 1- alpha)
    W_q_new = W_q * scale_q
    W_k_new = W_k * scale_k
    max_post = theta * max_score
    return W_q_new.round(decimals = 4), W_k_new.round(decimals = 4), clipped, round(max_post.item(), 4)