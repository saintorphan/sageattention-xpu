"""Reference backend in plain PyTorch.

It follows SageAttention's algorithm (smoothed K, per-block INT8 Q and K, FP32 softmax, FP16 P.V) with
ordinary tensor ops, so it is slow and memory hungry: it is the yardstick the fast kernels must match.
QK^T uses fp32 matmul on INT8 values. That is exact while D * 127 * 127 < 2**24, i.e. head size <= 1040.
"""
import math

import torch

from .quant import quant_per_block, smooth_k

BLOCK_Q = 128
BLOCK_K = 64


def attention(q, k, v, is_causal=False, sm_scale=None, do_smooth_k=True, q_chunk=1024):
    """q, k, v: [B, H, N, D] (HND). Returns [B, H, Nq, D] in q's dtype."""
    b, h, nq, d = q.shape
    nk = k.shape[-2]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)
    if do_smooth_k:
        k, _ = smooth_k(k)

    q8, qs = quant_per_block(q, BLOCK_Q, sm_scale)
    k8, ks = quant_per_block(k, BLOCK_K)
    # per-token scales
    qs_tok = qs.repeat_interleave(BLOCK_Q, dim=-1)[..., :nq]
    ks_tok = ks.repeat_interleave(BLOCK_K, dim=-1)[..., :nk]
    kf = k8.float()

    out = torch.empty(b, h, nq, v.shape[-1], dtype=q.dtype, device=q.device)
    vh = v.half()
    for i0 in range(0, nq, q_chunk):
        i1 = min(nq, i0 + q_chunk)
        s = torch.matmul(q8[:, :, i0:i1].float(), kf.transpose(-1, -2))
        s = s * qs_tok[:, :, i0:i1, None] * ks_tok[:, :, None, :]
        if is_causal:
            rows = torch.arange(i0, i1, device=q.device)[:, None] + (nk - nq)
            cols = torch.arange(nk, device=q.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        p = torch.softmax(s, dim=-1)
        out[:, :, i0:i1] = torch.matmul(p.half(), vh).to(q.dtype)
    return out
