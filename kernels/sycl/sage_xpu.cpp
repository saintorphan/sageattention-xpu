// sageattention-xpu: fused attention on the XMX units of Intel GPUs through SYCL joint_matrix, callable on PyTorch XPU tensors.
// scores = (INT8 Q) x (INT8 K)^T on XMX, online softmax in FP32 on the EU registers, output = P (FP16) x V (FP16) on XMX.
// One sub-group computes QB blocks of TM query rows of one head against all keys, TN keys at a time; the scores never leave the EU.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <mutex>
using namespace sycl;
using namespace sycl::ext::oneapi::experimental::matrix;
using pv_t = sycl::half;
constexpr size_t SG = 16, QB = 2, TM = 8, TN = 16, D = 128, KC = D / 32, VT = D / 16, RB = TM * QB, GC = 8;
constexpr float GT = 16.0f;   // with GC * TN = 128 keys between checks an accumulator stays under (16 + 128) x the largest value
template <typename T> static inline auto gp(T* p) { return address_space_cast<access::address_space::global_space, access::decorated::no>(p); }

// tensors arrive as raw 16-bit words: FP16 (dtype 0) or BF16 (dtype 1)
static inline float to_float(uint16_t w, int dtype) { return dtype ? sycl::bit_cast<float>((uint32_t)w << 16) : (float)sycl::bit_cast<sycl::half>(w); }
static inline uint16_t from_float(float f, int dtype) {
  if (!dtype) return sycl::bit_cast<uint16_t>(sycl::half(f));
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
}

struct Scratch { context ctx; int8_t* q8 = nullptr; int8_t* kp = nullptr; pv_t* v = nullptr; float* qs = nullptr; float* kw = nullptr; float* vm = nullptr; float* vs = nullptr; size_t nq = 0, nk = 0, nh = 0; };
static Scratch* scratch = nullptr;
static std::mutex lock;

extern "C" void sage_xpu_release() {
  std::lock_guard<std::mutex> g(lock);
  if (!scratch) return;
  for (void* p : {(void*)scratch->q8, (void*)scratch->kp, (void*)scratch->v, (void*)scratch->qs, (void*)scratch->kw, (void*)scratch->vm, (void*)scratch->vs}) if (p) sycl::free(p, scratch->ctx);
  delete scratch; scratch = nullptr;
}

// q (H, NQ, 128), k and v (H, NK, 128), out (H, NQ, 128): contiguous USM device memory of the queue's context, all FP16 or all BF16.
// skip: a step of 16 keys is dropped for a group of 16 query rows when every score is more than -skip under its row's running maximum
// (pass a very negative number for exact attention). The kernel is queued on the caller's (in-order) queue and not waited for.
extern "C" int sage_xpu_attention(void* queue_ptr, const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int dtype,
                                  size_t H, size_t NQ, size_t NK, float scale, float skip) {
  try {
    queue& Q = *static_cast<queue*>(queue_ptr);
    const size_t NQp = (NQ + RB - 1) / RB * RB, NKp = (NK + TN - 1) / TN * TN;   // padded to whole tiles; padded keys are masked
    std::lock_guard<std::mutex> g(lock);
    if (scratch && scratch->ctx != Q.get_context()) { lock.unlock(); sage_xpu_release(); lock.lock(); }
    if (!scratch) scratch = new Scratch{Q.get_context()};
    Scratch& S = *scratch;
    if (S.nq < H * NQp) { if (S.q8) { Q.wait(); sycl::free(S.q8, S.ctx); sycl::free(S.qs, S.ctx); } S.q8 = malloc_device<int8_t>(H * NQp * D, Q); S.qs = malloc_device<float>(H * NQp, Q); S.nq = H * NQp; }
    if (S.nk < H * NKp) { if (S.kp) { Q.wait(); sycl::free(S.kp, S.ctx); sycl::free(S.v, S.ctx); sycl::free(S.kw, S.ctx); sycl::free(S.vs, S.ctx); } S.vs = malloc_device<float>(H * (NKp + 2 * D), Q); S.kp = malloc_device<int8_t>(H * NKp * D, Q); S.v = malloc_device<pv_t>(H * NKp * D, Q); S.kw = malloc_device<float>(H * NKp, Q); S.nk = H * NKp; }
    if (S.nh < H) { if (S.vm) { Q.wait(); sycl::free(S.vm, S.ctx); } S.vm = malloc_device<float>(H * D, Q); S.nh = H; }
    if (!S.q8 || !S.qs || !S.kp || !S.v || !S.kw || !S.vm || !S.vs) return 2;
    int8_t* Q8 = S.q8; int8_t* Kp = S.kp; pv_t* V = S.v; float* qs = S.qs; float* kw = S.kw; float* vm = S.vm; float* vs = S.vs;

    // queries: INT8 with one scale per row (the softmax scale folded in)
    Q.parallel_for(range<1>(H * NQp), [=](id<1> r) {
      const size_t h = r[0] / NQp, n = r[0] % NQp;
      int8_t* dst = Q8 + r[0] * D;
      if (n >= NQ) { for (size_t d = 0; d < D; d++) dst[d] = 0; qs[r[0]] = 0.0f; return; }
      const uint16_t* src = q + (h * NQ + n) * D;
      float mx = 1e-20f;
      for (size_t d = 0; d < D; d++) mx = sycl::fmax(mx, sycl::fabs(to_float(src[d], dtype)));
      const float inv = 127.0f / mx;
      for (size_t d = 0; d < D; d++) dst[d] = (int8_t)sycl::rint(to_float(src[d], dtype) * inv);
      qs[r[0]] = mx * (1.0f / 127.0f) * scale;
    });
    // keys: INT8 in the XMX-packed layout of each TN keys, (H, NKp / TN, KC, 8, TN * 4), one scale per key; a negative scale masks padding
    Q.parallel_for(range<1>(H * NKp), [=](id<1> r) {
      const size_t h = r[0] / NKp, n = r[0] % NKp;
      int8_t* dst = Kp + h * NKp * D + (n / TN) * (D * TN) + (n % TN) * 4;
      if (n >= NK) { for (size_t d = 0; d < D; d++) dst[(d / 4) * (TN * 4) + d % 4] = 0; kw[r[0]] = -1.0f; return; }
      const uint16_t* src = k + (h * NK + n) * D;
      float mx = 1e-20f;
      for (size_t d = 0; d < D; d++) mx = sycl::fmax(mx, sycl::fabs(to_float(src[d], dtype)));
      const float inv = 127.0f / mx;
      for (size_t d = 0; d < D; d++) dst[(d / 4) * (TN * 4) + d % 4] = (int8_t)sycl::rint(to_float(src[d], dtype) * inv);
      kw[r[0]] = mx * (1.0f / 127.0f);
    });
    // values: FP16, padded with zeros, with the mean over the keys of each head taken out. A row's probabilities sum to one, so the mean
    // is added back to the result unchanged; what the FP16 accumulators sum is then centred, which keeps a row of flat attention
    // over thousands of keys from swamping them.
    const size_t MC = 256, chunks = (NK + MC - 1) / MC;   // the mean in two stages, so that the first has many short work-items
    Q.parallel_for(range<3>(H, chunks, D), [=](id<3> i) {
      const size_t n0 = i[1] * MC, n1 = n0 + MC < NK ? n0 + MC : NK;
      const uint16_t* src = v + i[0] * NK * D + i[2];
      float sum = 0.0f;
      for (size_t n = n0; n < n1; n++) sum += to_float(src[n * D], dtype);
      vs[(i[0] * chunks + i[1]) * D + i[2]] = sum;
    });
    Q.parallel_for(range<2>(H, D), [=](id<2> i) {
      float sum = 0.0f;
      for (size_t c = 0; c < chunks; c++) sum += vs[(i[0] * chunks + c) * D + i[1]];
      vm[i[0] * D + i[1]] = sum / (float)NK;
    });
    Q.parallel_for(range<2>(H * NKp, D), [=](id<2> i) {
      const size_t h = i[0] / NKp, n = i[0] % NKp;
      V[i[0] * D + i[1]] = n < NK ? pv_t(sycl::clamp(to_float(v[(h * NK + n) * D + i[1]], dtype) - vm[h * D + i[1]], -400.0f, 400.0f)) : pv_t(0.0f);   // 144 x 400 stays inside FP16
    });

    const size_t blocks = NQp / RB;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    Q.parallel_for(nd_range<2>({H * blocks, SG}, {1, SG}), props, [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
      sub_group sg = it.get_sub_group();
      const size_t g = it.get_global_id(0), h = g / blocks, m0 = (g % blocks) * RB, col = it.get_local_id(1);
      joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qa[QB][KC];
      joint_matrix<sub_group, pv_t, use::accumulator, TM, TN> o[QB][VT];
      float m[QB][TM], l[QB][TM], sc[QB][TM], gn[QB][TM];
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {
        #pragma unroll
        for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, qa[b][c], gp(Q8 + (h * NQp + m0 + b * TM) * D + c * 32), D);
        #pragma unroll
        for (size_t t = 0; t < VT; t++) joint_matrix_fill(sg, o[b][t], pv_t(0.0f));
        #pragma unroll
        for (size_t r = 0; r < TM; r++) { m[b][r] = -1e30f; l[b][r] = 0.0f; gn[b][r] = 1.0f; sc[b][r] = qs[h * NQp + m0 + b * TM + r]; }
      }
      const int8_t* kh = Kp + h * NKp * D;
      const pv_t* vh = V + h * NKp * D;
      const float* kwh = kw + h * NKp;
      for (size_t j = 0; j < NKp; j += TN) {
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
        // a work-item owns one key (column) of a tile, its TM elements in row order: the softmax runs on the registers, SIMD across the
        // sub-group, and the key's scale is one load per step
        const float w = kwh[j + col];
        float x[QB][TM], over = -1e30f;
        #pragma unroll
        for (size_t b = 0; b < QB; b++) {
          size_t i = 0; joint_matrix_apply(sg, s[b], [&](int32_t& e) { x[b][i] = w < 0.0f ? -1e30f : (float)e * sc[b][i] * w; over = sycl::fmax(over, x[b][i] - m[b][i]); i++; });
        }
        const float top = reduce_over_group(sg, over, maximum<float>());
        if (top < skip) continue;
        if (top > 0.0f) {  // a score above its row's maximum, anywhere in the step: one reduction instead of one per row
          #pragma unroll
          for (size_t b = 0; b < QB; b++) {
            float al[TM];
            #pragma unroll
            for (size_t r = 0; r < TM; r++) {
              const float nm = sycl::fmax(m[b][r], reduce_over_group(sg, x[b][r], maximum<float>()));
              al[r] = sycl::exp(m[b][r] - nm); l[b][r] *= al[r]; m[b][r] = nm;
            }
            #pragma unroll
            for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](pv_t& e) { e = pv_t((float)e * al[i]); i++; }); }
          }
        }
        #pragma unroll
        for (size_t b = 0; b < QB; b++) {
          joint_matrix_fill(sg, p[b], pv_t(0.0f));
          size_t i = 0; joint_matrix_apply(sg, p[b], [&](pv_t& e) { const float pr = sycl::native::exp(x[b][i] - m[b][i]); l[b][i] += pr; e = (pv_t)(pr * gn[b][i]); i++; });
        }
        #pragma unroll
        for (size_t t = 0; t < VT; t++) {
          joint_matrix<sub_group, pv_t, use::b, TN, 16, layout::row_major> vb;
          joint_matrix_load(sg, vb, gp(vh + j * D + t * 16), D);
          #pragma unroll
          for (size_t b = 0; b < QB; b++) joint_matrix_mad(sg, o[b][t], p[b], vb, o[b][t]);
        }
        // The accumulators hold the sum before it is normalized: on a row of flat attention that is thousands of values and FP16
        // overflows. Every GC steps the sum of probabilities of each row is checked and, where it has grown, the row's accumulators
        // and the gain of its later probabilities are divided by 64.
        if ((j / TN) % GC == GC - 1) {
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
              for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](pv_t& e) { e = pv_t((float)e * f[i]); i++; }); }
            }
          }
        }
      }
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {
        const size_t row = m0 + b * TM;
        uint16_t* dst = out + (h * NQ + row) * D;
        float inv[TM];
        #pragma unroll
        for (size_t r = 0; r < TM; r++) inv[r] = 1.0f / (reduce_over_group(sg, l[b][r], plus<float>()) * gn[b][r]);
        #pragma unroll
        for (size_t t = 0; t < VT; t++) { const float mean = vm[h * D + t * 16 + col]; size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](pv_t& e) { if (row + i < NQ) dst[i * D + t * 16 + col] = from_float((float)e * inv[i] + mean, dtype); i++; }); }
      }
    });
    return 0;
  } catch (const sycl::exception& e) {
    fprintf(stderr, "sage_xpu_attention: %s\n", e.what());
    return 1;
  }
}
