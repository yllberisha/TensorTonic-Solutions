import torch
import torch.nn.functional as F

def max_pool2d(x: torch.Tensor,
               kernel_size: int,
               stride: int) -> torch.Tensor:
    """
    Returns the max-pooled tensor with shape (B, H_out, W_out, C) in NHWC layout and the dtype of x.
    """
    # NHWC -> NCHW
    x = x.permute(0, 3, 1, 2)
    x = F.max_pool2d(x, kernel_size=kernel_size, stride=stride)

    return x.permute(0, 2, 3, 1)