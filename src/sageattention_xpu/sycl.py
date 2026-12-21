"""sageattention-xpu: fused attention for PyTorch XPU tensors on the XMX units of Intel GPUs.

    from sageattention_xpu import attention
    out = attention(q, k, v)             # (..., heads, tokens, 128), FP16 or BF16, like F.scaled_dot_product_attention
    out = attention(q, k, v, skip=-5.0)  # drop steps whose scores are all more than 5 under their row's running maximum
"""
import ctypes, math, os
import torch

_lib = None

def _load():
    global _lib
    if _lib is None:
        path = os.environ.get("SAGE_XPU_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsage_xpu.so")
        lib = ctypes.CDLL(path)
        lib.sage_xpu_attention.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] + [ctypes.c_size_t] * 3 + [ctypes.c_float] * 2
        lib.sage_xpu_attention.restype = ctypes.c_int
        _lib = lib
    return _lib

_DTYPES = {torch.float16: 0, torch.bfloat16: 1}

def supported(q, k, v):
    return (q.device.type == "xpu" and q.dtype in _DTYPES and k.dtype == q.dtype and v.dtype == q.dtype and q.dim() >= 3
            and q.shape[-1] == 128 and k.shape[-1] == 128 and v.shape[-1] == 128 and q.shape[:-2] == k.shape[:-2] == v.shape[:-2]
            and k.shape[-2] == v.shape[-2])

def attention(q, k, v, scale=None, skip=None):
    """Attention of q (..., NQ, 128) over k, v (..., NK, 128). No mask, no dropout. The result is queued, not waited for."""
    if not supported(q, k, v):
        raise ValueError("sageattention_xpu.attention: XPU tensors of one dtype (float16 or bfloat16) with head dimension 128")
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    nq, nk = q.shape[-2], k.shape[-2]
    heads = q.numel() // (nq * 128)
    out = torch.empty_like(q)
    queue = torch.xpu.current_stream().sycl_queue
    rc = _load().sage_xpu_attention(queue, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), _DTYPES[q.dtype], heads, nq, nk,
                                    1.0 / math.sqrt(128) if scale is None else float(scale), -1e30 if skip is None else float(skip))
    if rc:
        raise RuntimeError(f"sage_xpu_attention failed ({rc})")
    return out
