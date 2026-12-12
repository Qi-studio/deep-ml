import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    optimizer.zero_grad()
    total_loss = 0.0
    for x, y in micro_batches:
        output = model(x)
        loss = criterion(output, y) / len(micro_batches)
        total_loss += loss.item()
        loss.backward()
    
    optimizer.step()

    return total_loss



