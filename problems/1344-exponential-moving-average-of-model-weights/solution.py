import torch
import torch.nn as nn


class EMA:
    def __init__(self, model, decay):
        # TODO: store decay and a detached clone of every named parameter
        self.decay = decay

        self.shadow = {
            name:parameter.detach().clone() for name, parameter in model.named_parameters()
        }

    def update(self, model):
        # TODO: shadow = decay * shadow + (1 - decay) * param, in place,
        #       without touching the live model
        with torch.no_grad():
            for name, param in model.named_parameters():
                self.shadow[name].mul_(self.decay)
                self.shadow[name].add_(param, alpha = 1 - self.decay)

    def copy_to(self, model):
        # TODO: write the shadow values into the model's parameters in place
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(self.shadow[name])
