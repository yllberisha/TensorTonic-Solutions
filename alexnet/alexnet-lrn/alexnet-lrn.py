import torch

def local_response_normalization(x: torch.Tensor, k: float, n: int,
                                 alpha: float, beta: float) -> torch.Tensor:
    """
    Returns the channel-normalized tensor in NHWC layout with the shape and dtype of x.
    """
    radius = n // 2
    squared = x.square()
    
    padded = torch.nn.functional.pad(
        squared, (radius, radius)
    )
    
    windows = padded.unfold(-1, n, 1)
    square_sum = windows.sum(dim=-1)
    # Apply normalization
    return x / (k + alpha * square_sum / n).pow(beta)