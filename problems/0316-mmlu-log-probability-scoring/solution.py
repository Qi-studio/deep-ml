import torch

def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics using PyTorch.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    log_probs = torch.as_tensor(log_probs)
    correct_answers = torch.as_tensor(correct_answers).unsqueeze(1)
    predictions = torch.argmax(log_probs, dim = -1, keepdim = True)

    accuracy = (predictions == correct_answers).float().mean().item()
    probs = torch.softmax(log_probs, dim = -1)
    correct_probs = torch.gather(probs, dim = -1, index = correct_answers)
    avg_correct_prob = correct_probs.mean().item()

    return {
        "accuracy": accuracy,
        "predictions": predictions.squeeze(1).tolist(),
        "avg_correct_prob": avg_correct_prob
    }

