
import torch

def dropout(x: torch.Tensor,
            p: float,
            training: bool,
            mask: torch.Tensor) -> torch.Tensor:

    if not training:
        return x.clone()

    return x * mask / (1 - p)
