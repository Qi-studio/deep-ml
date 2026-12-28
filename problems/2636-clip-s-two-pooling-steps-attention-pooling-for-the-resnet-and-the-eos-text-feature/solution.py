import numpy as np


def attention_pool(fmap, pos_emb, Wq, Wk, Wv, Wo, n_heads):
    """Pool an (H, W, C) grid with multi-head attention queried by the global average; return (out, weights)."""
    H, W, C = fmap.shape
    if n_heads <= 0 or C % n_heads !=0:
        raise ValueError("Invalid number of heads")
    
    d_h = C // n_heads
    M = H * W + 1
    tokens = fmap.reshape(H*W, C)
    mean_token = tokens.mean(axis = 0, keepdims = True)
    tokens = np.concatenate([mean_token, tokens], axis = 0)
    tokens = tokens + pos_emb

    Q = tokens[0] @ Wq
    K = tokens @ Wk
    V = tokens @ Wv

    Q = Q.reshape(n_heads, d_h)
    K = K.reshape(M, n_heads, d_h).transpose(1, 0, 2)
    V = V.reshape(M, n_heads, d_h).transpose(1, 0, 2)

    head_outputs = []
    weights = []

    for h in range(n_heads):
        scores = K[h] @ Q[h] / np.sqrt(d_h)
        exp_scores = np.exp(scores - np.max(scores))
        attn = exp_scores / np.sum(exp_scores)
        head_output = attn @ V[h]

        head_outputs.append(head_output)
        weights.append(attn)
    out = np.concatenate(head_outputs) @ Wo

    return out, np.stack(weights, axis = 0)

def text_features(hidden, token_ids, eos_id, gain, bias, W_text, eps=1e-5):
    """Top-layer vector at the first eos token, layer-normalised, then projected."""
    B, L, d_t = hidden.shape
    eos_mask = token_ids == eos_id
    if not np.all(eos_mask.any(axis = 1)):
        raise ValueError("Missing EOS token")
    eos_positions = np.argmax(eos_mask, axis = 1)
    features = hidden[np.arange(B), eos_positions]

    mean = features.mean(axis = -1, keepdims = True)
    var = features.var(axis = -1, keepdims = True)
    normalized = (features - mean) / np.sqrt(var + eps)
    normalized = normalized * gain + bias

    return normalized @ W_text
