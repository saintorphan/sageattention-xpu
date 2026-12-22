// sageattention-xpu: Veda block-sparse attention on the XMX units of Intel GPUs (SYCL joint_matrix), callable on PyTorch XPU tensors.
//
// Contract: src/sageattention_xpu/veda.py (its reference_attend is the oracle; tests/test_veda.py checks the two against each other).
//
//   q, k, v      (slots, heads, 128) FP16 (dtype 0) or BF16 (dtype 1), slots % 128 == 0, self-attention
//   index        (heads, slots / 128, width) int32: the key tiles (128 keys) each query tile keeps
//   count        (heads, slots / 128) int32: used entries of index
//   valid        (slots / 128) int32: real rows of each key tile (a prefix; the rest is padding)
//   out          (slots, heads, 128), dtype of q. Scale 1 / sqrt(128). A query tile that keeps nothing gets zeros.
//
// The kernel is sage_xpu.cpp's dense one (INT8 scores with a scale per query row and per key, online softmax on the tile
// registers, FP16 value product with centred values and the gain check against FP16 overflow, two blocks of 8 query rows per
// sub-group), with two changes:
//   - the prepare kernels read the token-major (slots, heads, 128) layout Veda uses and write the head-major buffers the main kernel
//     reads, so no transpose is needed in PyTorch;
//   - the key loop walks index[head, query tile, :count] instead of every key, and stops inside a key tile at its valid prefix.
//     A skipped tile costs nothing, so the time follows the kept fraction.
// Watch (performance): kept key tiles are scattered, so they stop being contiguous in the cache, and a short key list gives the two
// query blocks of a sub-group less work to overlap. Both are visible in bench/bench_veda.py against the dense kernel.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <mutex>
using namespace sycl;
using namespace sycl::ext::oneapi::experimental::matrix;

namespace veda {
using pv_t = sycl::half;
constexpr size_t SG = 16, QB = 2, TM = 8, TN = 16, D = 128, KC = D / 32, VT = D / 16, RB = TM * QB, GC = 8, TILE = 128;
constexpr float GT = 16.0f;   // as in sage_xpu.cpp: GC * TN keys between gain checks keep an accumulator inside FP16
template <typename T> static inline auto gp(T* p) { return address_space_cast<access::address_space::global_space, access::decorated::no>(p); }

static inline float to_float(uint16_t w, int dtype) { return dtype ? sycl::bit_cast<float>((uint32_t)w << 16) : (float)sycl::bit_cast<sycl::half>(w); }
static inline uint16_t from_float(float f, int dtype) {
  if (!dtype) return sycl::bit_cast<uint16_t>(sycl::half(f));
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
}

struct Scratch { context ctx; int8_t* q8 = nullptr; int8_t* kp = nullptr; pv_t* v = nullptr; float* qs = nullptr; float* kw = nullptr; float* vm = nullptr; float* vs = nullptr; size_t n = 0, nh = 0; };
static Scratch* scratch = nullptr;
static std::mutex lock;
}  // namespace veda

extern "C" void sage_xpu_veda_release() {
  using namespace veda;
  std::lock_guard<std::mutex> g(lock);
  if (!scratch) return;
  for (void* p : {(void*)scratch->q8, (void*)scratch->kp, (void*)scratch->v, (void*)scratch->qs, (void*)scratch->kw, (void*)scratch->vm, (void*)scratch->vs}) if (p) sycl::free(p, scratch->ctx);
  delete scratch; scratch = nullptr;
}

// Returns 0, 1 on a SYCL exception (printed), 2 when scratch memory cannot be allocated, 22 on bad sizes. Queued on the caller's
// (in-order) queue and not waited for.
extern "C" int sage_xpu_veda_attend(void* queue_ptr, const void* q_ptr, const void* k_ptr, const void* v_ptr, const int* index, const int* count,
                                    const int* valid, void* out_ptr, int dtype, size_t N, size_t H, size_t width) {
  using namespace veda;
  if (N == 0 || N % TILE || H == 0 || width == 0) return 22;
  try {
    queue& Q = *static_cast<queue*>(queue_ptr);
    const uint16_t* q = static_cast<const uint16_t*>(q_ptr);
    const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
    const uint16_t* v = static_cast<const uint16_t*>(v_ptr);
    uint16_t* out = static_cast<uint16_t*>(out_ptr);
    const size_t tiles = N / TILE;
    const float scale = 1.0f / sycl::sqrt((float)D);

    std::lock_guard<std::mutex> g(lock);
    if (scratch && scratch->ctx != Q.get_context()) { lock.unlock(); sage_xpu_veda_release(); lock.lock(); }
    if (!scratch) scratch = new Scratch{Q.get_context()};
    Scratch& S = *scratch;
    if (S.n < H * N) {
      if (S.q8) { Q.wait(); for (void* p : {(void*)S.q8, (void*)S.kp, (void*)S.v, (void*)S.qs, (void*)S.kw}) sycl::free(p, S.ctx); }
      S.q8 = malloc_device<int8_t>(H * N * D, Q); S.kp = malloc_device<int8_t>(H * N * D, Q); S.v = malloc_device<pv_t>(H * N * D, Q);
      S.qs = malloc_device<float>(H * N, Q); S.kw = malloc_device<float>(H * N, Q); S.n = H * N;
    }
    if (S.nh < H * (tiles + 1)) {
      if (S.vm) { Q.wait(); sycl::free(S.vm, S.ctx); sycl::free(S.vs, S.ctx); }
      S.vm = malloc_device<float>(H * D, Q); S.vs = malloc_device<float>(H * tiles * D, Q); S.nh = H * (tiles + 1);
    }
    if (!S.q8 || !S.qs || !S.kp || !S.v || !S.kw || !S.vm || !S.vs) return 2;
    int8_t* Q8 = S.q8; int8_t* Kp = S.kp; pv_t* V = S.v; float* qs = S.qs; float* kw = S.kw; float* vm = S.vm; float* vs = S.vs;

    // queries: INT8 with one scale per row (the softmax scale folded in), head-major (H, N, D)
    Q.parallel_for(range<1>(H * N), [=](id<1> r) {
      const size_t h = r[0] / N, n = r[0] % N;
      const uint16_t* src = q + (n * H + h) * D;
      int8_t* dst = Q8 + r[0] * D;
      float mx = 1e-20f;
      for (size_t d = 0; d < D; d++) mx = sycl::fmax(mx, sycl::fabs(to_float(src[d], dtype)));
      const float inv = 127.0f / mx;
      for (size_t d = 0; d < D; d++) dst[d] = (int8_t)sycl::rint(to_float(src[d], dtype) * inv);
      qs[r[0]] = mx * (1.0f / 127.0f) * scale;
    });
    // keys: INT8 in the XMX-packed layout of each TN keys, (H, N / TN, KC, 8, TN * 4), one scale per key; padding rows of a key tile
    // (past its valid prefix) get a negative scale, which masks them
    Q.parallel_for(range<1>(H * N), [=](id<1> r) {
      const size_t h = r[0] / N, n = r[0] % N;
      int8_t* dst = Kp + h * N * D + (n / TN) * (D * TN) + (n % TN) * 4;
      if ((int)(n % TILE) >= valid[n / TILE]) { for (size_t d = 0; d < D; d++) dst[(d / 4) * (TN * 4) + d % 4] = 0; kw[r[0]] = -1.0f; return; }
      const uint16_t* src = k + (n * H + h) * D;
      float mx = 1e-20f;
      for (size_t d = 0; d < D; d++) mx = sycl::fmax(mx, sycl::fabs(to_float(src[d], dtype)));
      const float inv = 127.0f / mx;
      for (size_t d = 0; d < D; d++) dst[(d / 4) * (TN * 4) + d % 4] = (int8_t)sycl::rint(to_float(src[d], dtype) * inv);
      kw[r[0]] = mx * (1.0f / 127.0f);
    });
    // values: FP16 with the mean over the real keys of each head taken out (added back at the end: a row's probabilities sum to one
    // over whatever keys it kept, so the centring holds for sparse rows too). The mean in two stages, one key tile per work-item first.
    Q.parallel_for(range<3>(H, tiles, D), [=](id<3> i) {
      const size_t n0 = i[1] * TILE, n1 = n0 + (size_t)sycl::clamp(valid[i[1]], 0, (int)TILE);
      float sum = 0.0f;
      for (size_t n = n0; n < n1; n++) sum += to_float(v[(n * H + i[0]) * D + i[2]], dtype);
      vs[(i[0] * tiles + i[1]) * D + i[2]] = sum;
    });
    Q.parallel_for(range<2>(H, D), [=](id<2> i) {
      float sum = 0.0f; int real = 0;
      for (size_t c = 0; c < tiles; c++) { sum += vs[(i[0] * tiles + c) * D + i[1]]; real += sycl::clamp(valid[c], 0, (int)TILE); }
      vm[i[0] * D + i[1]] = real ? sum / (float)real : 0.0f;
    });
    Q.parallel_for(range<2>(H * N, D), [=](id<2> i) {
      const size_t h = i[0] / N, n = i[0] % N;
      const bool real = (int)(n % TILE) < valid[n / TILE];
      V[i[0] * D + i[1]] = real ? pv_t(sycl::clamp(to_float(v[(n * H + h) * D + i[1]], dtype) - vm[h * D + i[1]], -400.0f, 400.0f)) : pv_t(0.0f);
    });

    const size_t blocks = N / RB;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    Q.parallel_for(nd_range<2>({H * blocks, SG}, {1, SG}), props, [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
      sub_group sg = it.get_sub_group();
      const size_t g = it.get_global_id(0), h = g / blocks, m0 = (g % blocks) * RB, col = it.get_local_id(1), qt = m0 / TILE;
      joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qa[QB][KC];
      joint_matrix<sub_group, pv_t, use::accumulator, TM, TN> o[QB][VT];
      float m[QB][TM], l[QB][TM], sc[QB][TM], gn[QB][TM];
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {
        #pragma unroll
        for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, qa[b][c], gp(Q8 + (h * N + m0 + b * TM) * D + c * 32), D);
        #pragma unroll
        for (size_t t = 0; t < VT; t++) joint_matrix_fill(sg, o[b][t], pv_t(0.0f));
        #pragma unroll
        for (size_t r = 0; r < TM; r++) { m[b][r] = -1e30f; l[b][r] = 0.0f; gn[b][r] = 1.0f; sc[b][r] = qs[h * N + m0 + b * TM + r]; }
      }
      const int8_t* kh = Kp + h * N * D;
      const pv_t* vh = V + h * N * D;
      const float* kwh = kw + h * N;
      const int* kept = index + (h * tiles + qt) * width;
      const int nkept = sycl::clamp(count[h * tiles + qt], 0, (int)width);
      // One flat loop over the steps of the kept tiles, like the dense kernel's key loop: nested loops (tiles, then steps) made the
      // compiler keep the per-row arrays in private memory (11 KB per work-item, 9x slower).
      constexpr size_t STEPS = TILE / TN;   // == GC: the gain check falls on the last step of every kept tile
      const size_t nsteps = (size_t)nkept * STEPS;
      for (size_t st = 0; st < nsteps; st++) {
          const int kt = kept[st / STEPS];
          const size_t off = (st % STEPS) * TN;
          if (kt < 0 || kt >= (int)tiles || (int)off >= valid[kt]) continue;   // a bad index, or a step of padding only
          const size_t j = (size_t)kt * TILE + off;
          joint_matrix<sub_group, int32_t, use::accumulator, TM, TN> s[QB];
          joint_matrix<sub_group, pv_t, use::a, TM, TN, layout::row_major> p[QB];
          {
            joint_matrix<sub_group, int8_t, use::b, 32, TN, layout::ext_intel_packed> kb[KC];
            #pragma unroll
            for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, kb[c], gp(kh + (j / TN) * (D * TN) + c * 8 * TN * 4), TN * 4);
            #pragma unroll
            for (size_t b = 0; b < QB; b++) {
              joint_matrix_fill(sg, s[b], 0);
              #pragma unroll
              for (size_t c = 0; c < KC; c++) joint_matrix_mad(sg, s[b], qa[b][c], kb[c], s[b]);
            }
          }
          const float w = kwh[j + col];
          float x[QB][TM], over = -1e30f;
          #pragma unroll
          for (size_t b = 0; b < QB; b++) {
            size_t i = 0; joint_matrix_apply(sg, s[b], [&](int32_t& el) { x[b][i] = w < 0.0f ? -1e30f : (float)el * sc[b][i] * w; over = sycl::fmax(over, x[b][i] - m[b][i]); i++; });
          }
          if (reduce_over_group(sg, over, maximum<float>()) > 0.0f) {   // a score above its row's maximum somewhere in the step
            #pragma unroll
            for (size_t b = 0; b < QB; b++) {
              float al[TM];
              #pragma unroll
              for (size_t r = 0; r < TM; r++) {
                const float nm = sycl::fmax(m[b][r], reduce_over_group(sg, x[b][r], maximum<float>()));
                al[r] = sycl::exp(m[b][r] - nm); l[b][r] *= al[r]; m[b][r] = nm;
              }
              #pragma unroll
              for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](pv_t& el) { el = pv_t((float)el * al[i]); i++; }); }
            }
          }
          #pragma unroll
          for (size_t b = 0; b < QB; b++) {
            joint_matrix_fill(sg, p[b], pv_t(0.0f));
            size_t i = 0; joint_matrix_apply(sg, p[b], [&](pv_t& el) { const float pr = sycl::native::exp(x[b][i] - m[b][i]); l[b][i] += pr; el = (pv_t)(pr * gn[b][i]); i++; });
          }
          #pragma unroll
          for (size_t t = 0; t < VT; t++) {
            joint_matrix<sub_group, pv_t, use::b, TN, 16, layout::row_major> vb;
            joint_matrix_load(sg, vb, gp(vh + j * D + t * 16), D);
            #pragma unroll
            for (size_t b = 0; b < QB; b++) joint_matrix_mad(sg, o[b][t], p[b], vb, o[b][t]);
          }
          if (st % GC == GC - 1) {   // the gain check of sage_xpu.cpp (a skipped padding step skips it too, as in the dense kernel)
            #pragma unroll
            for (size_t b = 0; b < QB; b++) {
              float f[TM]; bool any = false;
              #pragma unroll
              for (size_t r = 0; r < TM; r++) {
                const bool big = reduce_over_group(sg, l[b][r], plus<float>()) * gn[b][r] > GT;
                f[r] = big ? 1.0f / 64 : 1.0f; gn[b][r] *= f[r]; any = any || big;
              }
              if (any) {
                #pragma unroll
                for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](pv_t& el) { el = pv_t((float)el * f[i]); i++; }); }
              }
            }
          }
      }
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {
        const size_t row = m0 + b * TM;
        float inv[TM];
        #pragma unroll
        for (size_t r = 0; r < TM; r++) {
          const float z = reduce_over_group(sg, l[b][r], plus<float>()) * gn[b][r];
          inv[r] = z > 0.0f ? 1.0f / z : -1.0f;   // -1: no real key kept, zeros like the reference's nan_to_num
        }
        #pragma unroll
        for (size_t t = 0; t < VT; t++) {
          const float mean = vm[h * D + t * 16 + col];
          size_t i = 0;
          joint_matrix_apply(sg, o[b][t], [&](pv_t& el) { out[((row + i) * H + h) * D + t * 16 + col] = from_float(inv[i] < 0.0f ? 0.0f : (float)el * inv[i] + mean, dtype); i++; });
        }
      }
    });
    return 0;
  } catch (const sycl::exception& e) {
    fprintf(stderr, "sage_xpu_veda_attend: %s\n", e.what());
    return 1;
  }
}
