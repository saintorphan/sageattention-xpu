# sageattention-xpu

SageAttention-style INT8 attention for Intel GPUs, starting with the Arc Pro B70 (Xe2 / Battlemage).

[SageAttention](https://github.com/thu-ml/SageAttention) makes attention faster by computing QK^T in INT8
with a smoothed K, and it is a big part of why video diffusion (Wan, HunyuanVideo, LTX) runs fast on NVIDIA.
It has no Intel GPU backend. Xe2 has INT8 matrix units (XMX) at roughly twice its BF16 rate, so the same
idea should pay off there.

## Status

| Part | State |
|---|---|
| API (`sageattn`, same call as SageAttention) | done |
| Reference backend (plain PyTorch, slow, exact algorithm) | done, tested against SDPA |
| SYCL dense kernel (`kernels/sycl/sage_xpu.cpp`, `sageattention_xpu.sycl.attention`) | works; at MiniMax H3's size 309 ms against 254 ms for SDPA, so not faster than SDPA yet |
| SYCL Veda block-sparse kernel (`kernels/sycl/veda_attend.cpp`, `sageattention_xpu.veda.attend`) | works, used by WanGP's MiniMax H3 Veda on Intel GPUs |
| triton-xpu kernel | not started |

Veda at MiniMax H3's size (29,056 tokens, 56 heads, head size 128) on an Arc Pro B70, `bench/bench_veda.py`:

| Tiles kept | 100 % | 50 % | 25 % | 10 % |
|---|---|---|---|---|
| ms (SDPA dense: 254) | 416 | 221 | 121 | 61 |

About 1 % relative error against exact attention under the same mask (0.6-0.8 % on real H3 activations). End to end in
WanGP (Singularity v1.3 with the Veda predictor, 243 frames 832x480, 4 steps): 71 s of denoising against 87 s with SDPA.

## Baseline (2026-12-20)

PyTorch SDPA on an Arc Pro B70 (torch 2.16.0+xpu, Ubuntu 24.04, kernel 6.17, firmware GuC 70.83), 40 heads,
head size 128, bf16, `bench/bench_attention.py`:

| N | SDPA ms | SDPA TFLOPS | reference ms | reference cos / rel L1 vs SDPA |
|---|---|---|---|---|
| 4096 | 3.96 | 86.7 | 56.3 | 0.99991 / 0.0132 |
| 8192 | 13.63 | 100.8 | 210.4 | 0.99991 / 0.0133 |
| 16384 | 56.23 | 97.8 | - | - |
| 32760 | 226.35 | 97.1 | - | - |

SDPA already runs near 100 TFLOPS here. Sage quantizes only the QK^T half to INT8 (P.V stays FP16; Xe2 has no
FP8), so even INT8 at twice the BF16 rate gives at most about 1.33x on attention. The kernel has to earn its
place against this baseline, and the share of a Wan step spent in attention decides what that is worth end to end.

## Plan

1. Measure the baseline: PyTorch SDPA on XPU at WanGP's shapes (`bench/bench_attention.py`), and how much of a
   Wan denoising step attention takes. Build the kernel only if attention is a large share and SDPA is well
   below the card's BF16 peak.
2. Port the algorithm (not the CUDA code) to triton-xpu: smoothed K, per-block INT8 Q (128 tokens) and K (64),
   INT8 QK^T, online softmax, FP16 P.V.
3. Match the reference: cosine similarity and relative L1 against SDPA at real shapes, then side-by-side video
   at fixed seeds (watch for temporal flicker, not only single frames).
4. SYCL-TLA / ESIMD only if Triton plateaus.
5. Publish as a pip package that WanGP (and others) can import the way they import `sageattention`.

## Install

Needs PyTorch for XPU and Intel oneAPI DPC++ (the 2026.2 compiler, the runtime PyTorch XPU ships with) for the SYCL kernels:

```sh
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install -e .
tools/build.sh          # builds src/sageattention_xpu/libsage_xpu.so; without it Veda falls back to the slow PyTorch reference
```

## Use

```python
from sageattention_xpu import sageattn
out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)   # q, k, v: [B, H, N, D]

from sageattention_xpu.veda import attend                       # block-sparse, see the contract in veda.py
out = attend(q, k, v, index, count, valid_count)
```

## Develop

```sh
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install -e ".[test]"
pytest
python bench/bench_attention.py
python bench/bench_veda.py
```

## Credits

The algorithm is from SageAttention (Jintao Zhang et al., "SageAttention: Accurate 8-Bit Attention for
Plug-and-play Inference Acceleration", ICLR 2025). This project re-implements it for Intel GPUs and is not
affiliated with the SageAttention authors.

## License

Apache-2.0, the same as SageAttention.
