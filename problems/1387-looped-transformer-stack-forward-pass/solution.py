import torch
import torch.nn as nn


class LoopedStack(nn.Module):
    def __init__(self, blocks, n_loops):
        super().__init__()
        # TODO: store the blocks in an nn.ModuleList and remember n_loops
        self.blocks = nn.ModuleList(blocks)
        self.n_loops = n_loops if n_loops else 1

    def forward(self, x, n_loops=None):
        # TODO: apply every block in order, n_loops times, reusing the same blocks
        # n_loops = n_loops if self.n_loops else 1
        n_loops = self.n_loops if n_loops is None else n_loops
        for _ in range(n_loops):
            for block in self.blocks:
                x = block(x)
        return x

    def block_applications(self, n_loops=None):
        # TODO: number of block applications in one forward pass
        n_loops = self.n_loops if n_loops is None else n_loops
        return len(self.blocks) * n_loops

    def shared_parameter_count(self):
        # TODO: parameters stored in the blocks (each block counted once)
        count = sum(parameter.numel() for parameter in self.blocks.parameters())
        return count

    def unrolled_parameter_count(self, n_loops=None):
        # TODO: parameters an unrolled model with the same number of block applications would store
        n_loops = self.n_loops if n_loops is None else n_loops
        return n_loops * self.shared_parameter_count()
