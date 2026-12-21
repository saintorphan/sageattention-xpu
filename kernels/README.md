# Kernels

Fast backends live here. None is built yet.

- `triton/`: first target. SageAttention's algorithm in triton-xpu (Intel's Triton backend): smoothed K,
  per-block INT8 Q/K, INT8 QK^T on XMX, online softmax, FP16 P.V. No inline PTX (it does not port).
- `sycl/`: only if Triton plateaus well short of the target, using SYCL-TLA / ESIMD.

Each backend registers itself in `src/sageattention_xpu/core.py` and must pass `tests/` against the
reference before it is used.

## SYCL prototype (2026-12-21)

`sycl/attention_proto.cpp` is the first fused kernel: INT8 Q x K^T on the XMX units through SYCL `joint_matrix`, online softmax in FP32, P x V in FP16 on XMX. One sub-group of 16 work-items computes 8 query rows of one head against every key, 16 keys at a time; the scores never leave the EU. It is a standalone benchmark with a float64 reference check, not yet bound to PyTorch.

Build and run (oneAPI 2026.2, Arc Pro B70):

    source /opt/intel/oneapi/2026.2/oneapi-vars.sh
    icpx -fsycl -O3 -DSTAGE=5 -DACC16 -DEXPF=sycl::native::exp sycl/attention_proto.cpp -o attention_proto
    ONEAPI_DEVICE_SELECTOR=level_zero:0 ./attention_proto

`sycl/matrix_query.cpp` lists the tile shapes a device exposes; `sycl/gemm_bench.cpp` measures plain joint_matrix GEMMs.

### Measured on the B70 (4 heads, 16,384 tokens, head dim 128; rate counts 4 N^2 H D)

| Version | Time | Rate | Error vs float64 (rel L1) |
|---|---|---|---|
| v0: softmax through joint_matrix_apply with coordinates | 125 ms | 4.4 TFLOPS | 3.7e-5 |
| v1: score tile stored to local memory, softmax as SIMD code (one key per work-item) | 30.7 ms | 17.9 | 3.7e-5 |
| v2: key tiles contiguous, lazy rescale, row sums kept per work-item | 26.6 ms | 20.7 | 3.7e-5 |
| v3: FP16 accumulators for P x V | 15.0 ms | 36.6 | 7.6e-4 |
| PyTorch SDPA on XPU (oneDNN fused kernel, bf16) | about 5.6 ms | 96-98 | |

v3 at 8 heads x 29,008 tokens: 87.6 ms, 39.3 TFLOPS.

Cost of the stages in v3 (same shape): INT8 scores 5.7 ms, P x V 5.0 ms, softmax and scratch traffic about 4.3 ms.

### What was learnt

- `joint_matrix_apply` with coordinates (and `joint_matrix_copy`) go element by element through `get_wi_data`: 9x slower than the products they sit between. Do element work on a tile stored to local memory instead: each work-item of the sub-group takes one column, which is SIMD16 on the EU.
- FP16 x FP16 with FP32 accumulators is about 3x slower than with FP16 accumulators (14.3 ms against 5.0 ms for the same products). BF16 behaves the same. The FP16 result is rounded at each 16-key step: relative error 7.6e-4, under BF16's own resolution, but a periodic flush into FP32 would restore 3.7e-5 if a model needs it.
- Pre-packed (`ext_intel_packed`) 16-bit B tiles are correct but slower than row-major ones. INT8 B tiles must be packed; storing the packed tiles of each 16 keys contiguously beats one long stride per packed row.
- Tiles of 32x32x64 run only with sub-group size 16 and are far slower than 8x16x16.
- `sycl::native::exp` is a little faster than `sycl::exp` with no visible change in error.
- Accumulator load and store take a layout argument; the coordinate form of apply lives in `sycl::ext::intel::experimental::matrix`.

### Next

1. Close the remaining 2.5x to oneDNN: several query blocks per sub-group so key and value tiles are loaded once for 16 or 24 rows, softmax over 32 or 64 keys per max update, and a look at the generated EU code for the products.
2. Tails (tokens not a multiple of 16), masks, separate query and key counts.
3. Bind to PyTorch XPU tensors (same SYCL queue), then wire into WanGP as an attention mode.
