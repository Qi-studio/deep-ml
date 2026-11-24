import torch

class DropoutLayer:
    def __init__(self, p: float):
        """Initialize the dropout layer.
        
        Attributes to set:
            self.p: the dropout rate
            self.mask: stores the dropout mask (initially None)
        """
        # Your code here
        if not 0<=p<1:
            raise ValueError("Dropout probability must be in [0, 1)")
        self.p = p
        self.mask = None
        self.training = None

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """Forward pass of the dropout layer.
        
        Generate a new mask on each training forward pass and store it in self.mask.
        """
        # Your code here
        self.training = training
        if training:
            self.mask = (torch.rand_like(x) > self.p).to(x.dtype)
            x = x * self.mask / (1 - self.p)
        else:
            self.mask = None
        return x

    def backward(self, grad: torch.Tensor) -> torch.Tensor:
        """Backward pass of the dropout layer.
        
        Use the stored self.mask from the most recent forward pass.
        """
        # Your code here
        if self.training is None:
            raise ValueError("Must call forward() before backward()")

        if self.mask is not None:
            return grad * self.mask / (1 - self.p)
        else:
            return grad