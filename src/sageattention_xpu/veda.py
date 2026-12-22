"""Veda block-sparse attention for PyTorch XPU tensors.

Drop-in for WanGP's models/minimax_h3/veda/sparse_int8.attend, whose kernel is Triton for NVIDIA SM80+:

    from sageattention_xpu.veda import attend
    out = attend(q, k, v, index, count, valid_count)

Contract (same as sparse_int8.attend):
- q, k, v: (slots, heads, 128), BF16 or FP16, slots a multiple of TILE (128). Self-attention: key tiles = query tiles.
- index: (heads, query tiles, max kept) INT32, the key tiles (128 keys each) each query tile attends to.
- count: (heads, query tiles) INT32, how many entries of index are used.
- valid_count: (key tiles,) INT32, real rows of each key tile; they are a prefix, the rest is padding.
- Scale 1 / sqrt(dim). Output (slots, heads, 128), same dtype as q.

Backends:
- native: the SYCL kernel `sage_xpu_veda_attend` in libsage_xpu.so (kernels/sycl/veda_attend.cpp, built by tools/build.sh).
  sage_xpu.cpp's dense kernel (INT8 scores, FP16 values, softmax on the tile registers, two query blocks per sub-group) with its
  key loop walking index[head, query tile, :count]. On the B70 at H3's size (29,056 slots, 56 heads; bench/bench_veda.py):
  416 ms with every tile kept, 221 / 121 / 61 ms at 50 / 25 / 10 %, against 254 ms for PyTorch SDPA; about 1 % relative error.
- reference: PyTorch, dense scores under a block mask. Correct and slow; the oracle for the native kernel, and lets Veda run end
  to end on XPU before the kernel exists.
"""
import ctypes
import torch

TILE = 128

_native = None


def _load_native():
    """The SYCL kernel if libsage_xpu.so exports it, else None."""
    global _native
    if _native is None:
        try:
            from .sycl import _load
            lib = _load()
            fn = lib.sage_xpu_veda_attend
            fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] + [ctypes.c_size_t] * 3
            fn.restype = ctypes.c_int
            _native = fn
        except (OSError, AttributeError):
            _native = False
    return _native or None


def block_mask(index, count, tiles):
    """(heads, query tiles, key tiles) boolean: which key tiles each query tile keeps."""
    heads, n_q, width = index.shape
    keep = torch.arange(width, device=index.device)[None, None, :] < count[:, :, None]
    mask = torch.zeros(heads, n_q, tiles, dtype=torch.bool, device=index.device)
    h, r, c = torch.nonzero(keep, as_tuple=True)
    mask[h, r, index[h, r, c].long()] = True
    return mask


@torch.no_grad()
def reference_attend(q, k, v, index, count, valid_count, chunk_tiles=16):
    slots, heads, dim = q.shape
    tiles = slots // TILE
    mask = block_mask(index, count, tiles)
    rows = torch.arange(TILE, device=q.device)
    key_valid = (rows[None, :] < valid_count.to(q.device)[:, None]).reshape(-1)
    out = torch.empty_like(q)
    scale = dim ** -0.5
    for h in range(heads):
        kh, vh = k[:, h].float(), v[:, h].float()
        for t0 in range(0, tiles, chunk_tiles):
            t1 = min(tiles, t0 + chunk_tiles)
            m = mask[h, t0:t1].repeat_interleave(TILE, 0).repeat_interleave(TILE, 1) & key_valid[None, :]
            s = (q[t0 * TILE:t1 * TILE, h].float() @ kh.T).mul_(scale).masked_fill_(~m, float("-inf"))
            p = torch.softmax(s, dim=-1).nan_to_num_(0.0)          # a query tile with nothing kept: zeros, like the kernel's guard
            out[t0 * TILE:t1 * TILE, h] = (p @ vh).to(q.dtype)
    return out


def attend(q, k, v, index, count, valid_count):
    if q.shape[0] % TILE or q.shape[-1] != 128:
        raise ValueError("sageattention_xpu.veda.attend: slots a multiple of 128, head dimension 128")
    native = _load_native() if q.device.type == "xpu" else None
    if native is None:
        return reference_attend(q, k, v, index, count, valid_count)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    index, count, valid_count = index.int().contiguous(), count.int().contiguous(), valid_count.int().contiguous()
    out = torch.empty_like(q)
    slots, heads, _ = q.shape
    rc = native(torch.xpu.current_stream().sycl_queue, q.data_ptr(), k.data_ptr(), v.data_ptr(), index.data_ptr(),
                count.data_ptr(), valid_count.data_ptr(), out.data_ptr(), {torch.float16: 0, torch.bfloat16: 1}[q.dtype],
                slots, heads, index.shape[-1])
    if rc:
        raise RuntimeError(f"sage_xpu_veda_attend failed ({rc})")
    return out
