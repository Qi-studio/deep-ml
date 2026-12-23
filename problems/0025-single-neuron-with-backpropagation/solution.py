import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    weights = initial_weights.clone().detach()
    bias = initial_bias
    mse_values = []
    n = features.shape[0]
    for _ in range(epochs):
        z = features @ weights + bias
        predictions = torch.sigmoid(z)
        errors = predictions - labels
        loss = torch.mean(errors ** 2)
        mse_values.append(round(loss.item(), 4))

        dp_dz = predictions * (1 - predictions)
        dL_dp = 2 / n * errors
        dL_dz = dL_dp * dp_dz
        dw = features.T @ dL_dz
        db = dL_dz.sum()

        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db.item()

    return (
        [round(w, 4) for w in weights.tolist()],
        round(bias, 4),
        mse_values
    )