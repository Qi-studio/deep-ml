import torch

def batch_requests(requests: list, max_batch_size: int, max_wait_time: float) -> list:
    """
    Group inference requests into batches based on size and time constraints.
    Uses PyTorch tensors for feature storage and torch.argsort for sorting.
    
    Args:
        requests: List of dicts with 'id', 'timestamp', 'features'
        max_batch_size: Maximum number of requests per batch
        max_wait_time: Maximum time to wait before processing a batch
    
    Returns:
        List of tuples: (request_ids, batched_features_tensor, process_time)
        where batched_features_tensor is a torch.Tensor of shape (batch_size, feature_dim)
    """
    # Your code here
    start_time = None
    last_time = None
    batched_features = []
    batched = []
    request_ids = []
    if len(requests) == 0:
        return []
    requests = sorted(requests, key = lambda k: k['timestamp'])
    for request in requests:
        if batched_features and (len(batched_features) == max_batch_size or request['timestamp'] - start_time > max_wait_time):
            batched.append((request_ids, torch.stack(batched_features, dim = 0), last_time))
            batched_features = []
            request_ids = []
        if not batched_features:
            start_time = request['timestamp']
            
        batched_features.append(torch.tensor(request["features"]))
        last_time = round(request['timestamp'], 4)
        request_ids.append(request["id"])
    if batched_features:
        batched.append((request_ids, torch.stack(batched_features, dim = 0), last_time))
    
    return batched