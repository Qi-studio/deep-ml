import torch
import torch.nn.functional as F

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Compute knowledge distillation loss using PyTorch.
    
    Args:
        student_logits: Logits from student model
        teacher_logits: Logits from teacher model
        temperature: Softmax temperature
        
    Returns:
        Distillation loss
    """
    # Your code here
    teacher_probs = F.softmax(teacher_logits / temperature, dim = -1)
    student_probs = F.log_softmax(student_logits / temperature, dim = -1)
    return temperature**2 * F.kl_div(student_probs, teacher_probs, reduction = "sum")