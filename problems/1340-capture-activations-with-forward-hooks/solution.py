import torch
import torch.nn as nn


def capture_activations(model, layer_names, x):
    # TODO: register a forward hook on each named submodule that stores its
    #       detached output under that name
    # TODO: run the model on x
    # TODO: remove every hook, then return the dict of captured activations
    activations = {}
    handles = []
    def make_hooks(name):
        def hook(module, inputs, outputs):
            activations[name] = outputs.detach()
        return hook
    
    try:
        for name in layer_names:
            module = model.get_submodule(name)
            handle = module.register_forward_hook(make_hooks(name))
            handles.append(handle)
        
        model(x)
    finally:
        for handle in handles:
            handle.remove()
    
    return activations