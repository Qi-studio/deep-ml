import numpy as np


def pooled_representations(layer_outputs, last_k=4):
    """Return (last, concat): patch means of the last layer, and of the last_k layers joined."""
    if last_k < 1 or len(layer_outputs) < last_k:
        raise ValueError("Invalid last_k")
    
    pooled = [np.mean(layer, axis = 1) for layer in layer_outputs[-last_k:]]

    return pooled[-1], np.concatenate(pooled, axis = 1)

def head_logits(Z, head, eps=1e-5):
    """Logits of a linear head, preceded by batch normalization if the head holds "mean" and "var"."""
    if "mean" in head and "var" in head:
        Z = (Z - head["mean"]) / np.sqrt(head["var"] + eps)
    
    return Z @ head["W"] + head["b"]


def linear_evaluation(layer_outputs, labels, heads, last_k=4):
    """Return (best_name, best_accuracy, accuracies) over the four representation/head combinations."""
    last, concat = pooled_representations(layer_outputs, last_k)
    labels = np.asarray(labels)
    representations = {"last": last, "concat": concat}
    accuracies = {}
    for name in ["last/linear", "last/bn", "concat/linear", "concat/bn"]:
        Z = representations[name.split("/")[0]]
        logits = head_logits(Z, heads[name])
        predictions = logits.argmax(axis = -1)
        accuracies[name] = float(np.mean(predictions == labels))
    best_name = max(accuracies, key = accuracies.get)
    return best_name, accuracies[best_name], accuracies

