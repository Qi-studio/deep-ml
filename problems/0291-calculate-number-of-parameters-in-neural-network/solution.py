import torch
import torch.nn as nn

def count_parameters(layers: list) -> int:
    """
    Count the total number of trainable parameters in a neural network
    using PyTorch's built-in nn modules.
    
    Args:
        layers: A list of dictionaries describing each layer.
                Each dict contains 'type' and layer-specific parameters.
    
    Returns:
        Total number of trainable parameters as an integer.
    """
    # Your code here
    total = 0
    for layer in layers:
        if layer["type"] == "dense":
            count = layer["input_size"] * layer["output_size"] + layer["output_size"] if layer["use_bias"] else layer["input_size"] * layer["output_size"]
        elif layer["type"] == "conv2d":
            k = layer["kernel_size"]
            if isinstance(k, int):
                kh, kw = k, k
            else:
                kh, kw = k
            count = kh * kw * layer["in_channels"] * layer["out_channels"]
            if layer["use_bias"]:
                count += layer["out_channels"]
        elif layer["type"] == "embedding":
            count = layer["num_embeddings"] * layer["embedding_dim"]
        else:
            raise ValueError("Unsupported layer type")
        
        total += count
        
    return total