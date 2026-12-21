"""Quantization helpers shared by every backend."""
import torch


def smooth_k(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract the mean of K over the sequence, per head and channel.

    For every query, q . (k - m) = q . k - q . m, and q . m is the same for all keys, so softmax and the
    output do not change. It removes the large shared channel offsets K often has, which would otherwise
    use up the INT8 range. Layout: [B, H, N, D]. Returns (k_smoothed, mean).
    """
    m = k.float().mean(dim=-2, keepdim=True)
    return (k.float() - m).to(k.dtype), m


def quant_per_block(x: torch.Tensor, block: int, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 quantization with one scale per block of `block` tokens.

    x: [B, H, N, D] float. `scale` is folded in first (the softmax scale for Q).
    Returns (x_int8 [B, H, N, D], scales [B, H, ceil(N / block)] float32).
    """
    b, h, n, d = x.shape
    nb = (n + block - 1) // block
    pad = nb * block - n
    xf = x.float() * scale
    if pad:
        xf = torch.nn.functional.pad(xf, (0, 0, 0, pad))
    xb = xf.view(b, h, nb, block, d)
    s = xb.abs().amax(dim=(-1, -2)).clamp_min(1e-8) / 127.0
    q = torch.round(xb / s[..., None, None]).clamp(-127, 127).to(torch.int8)
    q = q.view(b, h, nb * block, d)[:, :, :n]
    return q, s
