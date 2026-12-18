"""Reference contract for the forward-only bias + ReLU exercise."""
import torch


def bias_relu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Accept contiguous, nonempty FP32 [M, N] and [N] on the same device."""
    if x.ndim != 2 or x.numel() == 0 or bias.shape != (x.shape[1],):
        raise ValueError("expected nonempty x[M,N] and bias[N]")
    if x.device != bias.device:
        raise ValueError("devices must match")
    if x.dtype != torch.float32 or bias.dtype != torch.float32:
        raise TypeError("only float32 is supported")
    if not x.is_contiguous() or not bias.is_contiguous():
        raise ValueError("inputs must be contiguous")
    if x.requires_grad or bias.requires_grad:
        raise ValueError("forward only")
    return torch.relu(x + bias)
