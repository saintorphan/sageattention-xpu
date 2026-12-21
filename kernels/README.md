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

### Update, same night: parity with oneDNN

`sycl/attention_proto.cpp` is now v5. Build with `-DQB=2` (the default) and run with the device compiler option for 256 registers:

    icpx -fsycl -O3 sycl/attention_proto.cpp -o attention_proto
    SYCL_PROGRAM_COMPILE_OPTIONS="-cl-intel-256-GRF-per-thread" ONEAPI_DEVICE_SELECTOR=level_zero:0 ./attention_proto

8 heads x 28,800 tokens, head dim 128 (oneDNN's fused SDPA at 96 TFLOPS would take about 35 ms):

| Version | Time | Rate |
|---|---|---|
| v3 (one query block, softmax through local memory) | 87 ms | 39 TFLOPS |
| v4: two query blocks per sub-group, loops unrolled, 256 registers | 52 ms | 65 |
| v5: softmax on the tile registers | 36.6 ms | 92 |

Stages of v4/v5 at this shape: INT8 scores 8.5 ms (200 TOPS), P x V 21.5 ms (79 TFLOPS), softmax 21 ms through local memory and 6.6 ms on registers.

What made the difference:

- Each `joint_matrix_mad` on an 8-row tile is one `dpas.8x8` instruction, run by the XMX unit like a send. Throughput comes from keeping several independent products in flight: two query blocks share every key and value tile.
- Arrays of joint matrices indexed by a loop variable are put in private memory (7 KB per thread) unless every loop over them is unrolled (`#pragma unroll`). With that and `-cl-intel-256-GRF-per-thread` two blocks fit in registers; three do not yet (67 TFLOPS), four spill badly.
- `joint_matrix_apply` without coordinates is cheap: a work-item owns one column of an 8 x 16 tile, its 8 elements in row order, so a counter inside the lambda is the row. Scores are read, probabilities written and accumulators rescaled in registers, with no local memory.
- Do not name a macro RM: SYCL headers use it.
- Read the EU code with `SYCL_DUMP_IMAGES=1`, then `ocloc compile -spirv_input -device bmg` and `ocloc disasm`; `.ze_info` shows grf_count and private_size.
- Larger FP16 tiles are fast once the accumulator is FP16: 32x32x64 reaches 82 TFLOPS and 32x16x64 59-87 in a plain GEMM where 8x16x16 gets 11-26. Not yet used in the kernel.

### v6: one reduction per step, optional skip (same night)

8 heads x 28,800 tokens, measured back to back: oneDNN's fused SDPA (PyTorch XPU, bf16) 33.9 ms, 100 TFLOPS; this kernel 34.8 ms, 97.6 TFLOPS (`-DQB=2`, 256 registers), error 7.7e-4 against float64.

- The online softmax checked every row's maximum at every step: 8 group reductions per query block, 5.3 ms of 36.8. Now each work-item tracks how far its scores exceed their row's maximum and one reduction per step decides whether any row needs the full update.
- Ablation of v5 at this shape: value product 15.2 ms, INT8 scores about 8.5 ms, max reductions 5.3 ms, exp 1.5 ms, the rest of the softmax (extracting scores, converting, inserting probabilities, row sums) about 6 ms. The loop body is about 800 EU instructions per step around 24 dpas, most of them moves.
- `-DSKIP=-16.6f` skips the value product of a step whose probabilities are all below FP16's smallest value (the same reduction decides). No effect on random data, where a step of 256 scores almost always has one near its row's maximum; to be measured on real activations.
- Tried and dropped: a third query block (registers: 86 TFLOPS with query tiles reloaded, a spill without), loading one key chunk at a time (slower, 78), value tiles stored contiguously (slower, 58), INT8 for the value product with error diffusion on UINT8 probabilities (`sycl/attention_int8pv.cpp`: correct, but 52 TFLOPS at one block, a spill at two, and 3.4% error on diffuse rows).

### Real activations, skip, and two dead ends (2026-12-21)

Inputs of three self-attention calls of a MiniMax H3 run (block 5 of step 1, and calls 225 and 380 of 400; 8 of 56 heads, 29,010 tokens, captured with `tools/dump_attention.py`) run through `sycl/attention_real.cpp`, checked on sampled rows against float64 attention computed from the model's own q, k, v. oneDNN's fused SDPA takes about 34 ms at this shape and PyTorch's bf16 result is 0.14% (relative L1) from the reference.

| Variant | Time (three calls) | Relative L1 error |
|---|---|---|
| dense, one key scale per head | 35.1 - 37.6 ms | 1.4 - 1.6% |
| dense, one scale per key (`-DKEYSCALE`) | 36.0 - 38.2 ms | 1.2 - 1.5% |
| `-DSKIP=-7` | 31.8 - 35.3 ms | 1.2 - 1.4% |
| `-DSKIP=-5` | 27.3 - 30.8 ms | 1.3 - 2.1% |
| `-DSKIP=-4` | 24.3 - 27.4 ms | 2.2 - 3.5% |
| `-DSKIP=-3` | 21.2 - 23.7 ms | 4.6 - 6.6% |

- The error of the dense kernel is the INT8 score quantization (cosine 0.9999 to the reference). A scale per key costs one load per step, because a work-item owns one key column. Centring the keys per head (`-DKMEAN`) changes nothing here.
- **The skip never ran before this commit**: the step maximum started at -1, so it could not fall under a threshold. The earlier line "no effect on random data" was a measurement of nothing.
- A step (16 keys x 16 query rows) is skipped when every score is more than SKIP under its row's running maximum. A single row has 64 - 82% of its steps under -7, but 16 rows rarely agree, so the useful thresholds are high: at -5 the kernel is 10 - 25% faster than oneDNN for a small rise in error. What threshold a video tolerates has to be judged on frames, not on this number.
- Skipping per query block (8 rows) instead of per step is slower: the conditional products cost 6 ms dense and the error at a given threshold is higher.
- Cache blocking, dead end. Wrapping the key index to 256 keys makes the dense kernel 27 ms instead of 35, so about 8 ms is tile loads missing the nearest cache. Two ways to block were tried: loops over key chunks inside the kernel (the compiler puts every tile in thread memory as soon as the tile code sits inside a second runtime loop: 10x slower, also with the loops written out by a generator), and one kernel launch per chunk of keys with the accumulators parked in memory between launches (`sycl/attention_chunked.cpp`: 39.9 ms at 2,048 keys per launch, 55 ms at 256; reloading 16 accumulator tiles and 8 query tiles per group costs more than the cache gives back).
- Compiler lesson: a tile that is loaded whole and stored whole in the same kernel goes to thread memory (`private_size` 10 KB); loading it whole and writing it out through `joint_matrix_apply` does not.
- Issuing the score products of step j + 1 before the softmax of step j (software pipelining) changes nothing: 35.0 ms.

### PyTorch binding and first WanGP run (2026-12-21)

`kernels/sycl/sage_xpu.cpp` is the kernel as a shared library (`tools/build.sh`), `sageattention_xpu.sycl.attention(q, k, v, scale=None, skip=None)` calls it on PyTorch XPU tensors through ctypes: PyTorch hands out its SYCL queue (`torch.xpu.current_stream().sycl_queue`) and USM pointers (`tensor.data_ptr()`), so the library needs no libtorch. FP16 or BF16, head dimension 128, any token counts (keys padded to 16 and masked through a negative key scale, query rows padded to 16 and not written), separate query and key counts, `grf_size<256>` as a kernel property instead of the environment variable.

Two things only real data showed:

- **FP16 accumulators overflow on flat attention.** The accumulators hold the sum before normalization; a row that attends evenly to 29,010 keys sums thousands of values. The first WanGP clips were black. Fix: the mean of the values over the keys of each head is taken out before the product and added back after (exact, since a row's probabilities sum to one), plus a gain check every 8 steps that divides a row's accumulators and later probabilities by 64 once its sum has grown. A test with flat rows over values of mean 30 went from 5% error (gain only) to 5e-5 (centred).
- **Preparation costs as much as the skip saves.** Quantizing and packing q, k, v is 6 ms of 43 at 8 heads x 28,800 (the kernel itself 37, PyTorch's SDPA 35.6).

MiniMax H3, 243 frames, 8 steps, same seed, against PyTorch SDPA at 23.1 s per step (before the two-stage mean, which takes about 0.2 s per step off):

| Attention | s per step | Clip |
|---|---|---|
| PyTorch SDPA (oneDNN) | 23.1 | reference |
| this kernel, dense | 26.2 | coherent, same scene, details differ |
| skip -5 | 23.4 | coherent, details differ more |
| skip -4 | 22.3 | coherent, wall colour drifts from the reference |

So: correct and usable end to end, not yet a speed-up worth its error. What would change that: quantizing inside the step that produces q and k (norm + RoPE) instead of in a separate pass, and query rows grouped so that the 16 rows of a group agree on which keys matter (a single row has 64 - 82% of its steps under -7, a group of 16 almost none).

### Where the attention kernel ends (2026-12-21)

Three measurements on the captured MiniMax inputs close the question of beating oneDNN's SDPA with this design on this model.

- **Scaling.** The standalone kernel is 34.7 ms at 8 heads and 258.7 ms at 56 (PyTorch SDPA: 34.2 and 250.9). The library version is about 10% slower than the standalone one (key scales, gain checks, BF16 output, padding guards) and adds 29 ms of preparation at 56 heads: 314 ms.
- **Reordering does not rescue the skip** (`tools/experiments/group_exp.py`, `perm_exp.py`). Sorting keys by k-means cluster and queries by their best cluster lowers the share of 16 x 16 tiles with a score within 5 of its row's maximum from 28 - 57% to 25 - 32%, but the kernel only goes from 35 - 39 ms to 34 - 36 ms at skip -5: a skipped step still pays for its INT8 scores and their extraction, which is more than half of a step.
- **A sparse kernel that skips the scores too has little room** (`tools/experiments/sel_exp.py`). MiniMax's self-attention is diffuse: an oracle that knows the true scores still has to compute 45 - 56% of them to keep everything within 5 of the row maximum. A centroid test that computes 40% loses 3% of the probability mass on average and 10 - 16% on the worst 1% of rows; at 25% it loses 8% and 30%.

So on this card and this model the dense oneDNN kernel is already close to what the XMX units give, and thresholded or clustered sparsity buys at most 10 - 15% of attention time for a visible change in the output. PyTorch's SDPA stays the attention path in the WanGP fork; this kernel stays as a working, tested joint_matrix reference (INT8 scores, FP16 values, online softmax on registers) and as the way to call SYCL kernels on PyTorch XPU tensors without libtorch.
