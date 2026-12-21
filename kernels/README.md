# Kernels

Fast backends live here. None is built yet.

- `triton/`: first target. SageAttention's algorithm in triton-xpu (Intel's Triton backend): smoothed K,
  per-block INT8 Q/K, INT8 QK^T on XMX, online softmax, FP16 P.V. No inline PTX (it does not port).
- `sycl/`: only if Triton plateaus well short of the target, using SYCL-TLA / ESIMD.

Each backend registers itself in `src/sageattention_xpu/core.py` and must pass `tests/` against the
reference before it is used.
