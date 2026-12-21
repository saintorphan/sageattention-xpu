"""Backend selection and the public API."""
import torch

from . import reference

_BACKENDS = {"reference": reference.attention}


def available_backends() -> list[str]:
    return list(_BACKENDS)


def sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, backend="auto", **kwargs):
    """INT8 attention with SageAttention's calling convention.

    tensor_layout: "HND" ([B, H, N, D]) or "NHD" ([B, N, H, D]).
    backend: "auto" picks the fastest available backend for the device; "reference" forces plain PyTorch.
    """
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError(f"tensor_layout must be HND or NHD, not {tensor_layout}")
    if tensor_layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if q.shape[1] != k.shape[1]:            # grouped-query attention: repeat K/V heads
        rep = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    name = "reference" if backend == "auto" else backend
    if name not in _BACKENDS:
        raise NotImplementedError(f"backend {name!r} is not built yet; available: {available_backends()}")
    out = _BACKENDS[name](q, k, v, is_causal=is_causal, sm_scale=sm_scale, **kwargs)
    return out.transpose(1, 2) if tensor_layout == "NHD" else out
