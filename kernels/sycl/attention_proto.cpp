// sageattention-xpu: fused attention on the XMX units through SYCL joint_matrix.
// scores = (INT8 Q) x (INT8 K)^T on XMX, online softmax in FP32, output = P (FP16) x V (FP16) on XMX.
// One sub-group computes QB blocks of TM query rows of one head against all keys, TN keys at a time; the scores never leave the EU.
#ifndef STAGE
#define STAGE 5
#endif
#ifndef QB
#define QB 2
#endif
#ifndef EXPF
#define EXPF sycl::native::exp
#endif
#ifndef LOGIT
#define LOGIT 1.0f
#endif
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace sycl;
using namespace sycl::ext::oneapi::experimental::matrix;
using pv_t = sycl::half;
#ifdef ACC32
using acc_t = float;
#else
using acc_t = pv_t;      // XMX accumulates FP16 natively; FP32 accumulators are about 3x slower
#endif
constexpr size_t SG = 16, TM = 8, TN = 16, D = 128, KC = D / 32, VT = D / 16, TILE = TM * TN;
template <typename T> static inline auto gp(T* p) { return address_space_cast<access::address_space::global_space, access::decorated::no>(p); }

// Q8 (H, N, D) INT8 with a scale per row qs (H, N); Kp (H, N / TN, KC, 8, TN * 4): the XMX-packed tiles of each TN keys, one scale per
// head ks (H); V (H, N, D) FP16; O (H, N, D) FP32
event attention(queue& q, const int8_t* Q8, const float* qs, const int8_t* Kp, const float* ks, const pv_t* V, float* O, size_t H, size_t N) {
  const size_t blocks = N / (TM * QB);
  return q.submit([&](handler& cgh) {
    cgh.parallel_for(nd_range<2>({H * blocks, SG}, {1, SG}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
      sub_group sg = it.get_sub_group();
      const size_t g = it.get_global_id(0), h = g / blocks, m0 = (g % blocks) * TM * QB, col = it.get_local_id(1);
      #ifndef QRELOAD
      joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qa[QB][KC];
#endif
      joint_matrix<sub_group, acc_t, use::accumulator, TM, TN> o[QB][VT];
      float m[QB][TM], l[QB][TM], sc[QB][TM];
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {
#ifndef QRELOAD
        #pragma unroll
        for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, qa[b][c], gp(Q8 + (h * N + m0 + b * TM) * D + c * 32), D);
#endif
        #pragma unroll
        for (size_t t = 0; t < VT; t++) joint_matrix_fill(sg, o[b][t], acc_t(0.0f));
        #pragma unroll
        for (size_t r = 0; r < TM; r++) { m[b][r] = -1e30f; l[b][r] = 0.0f; sc[b][r] = qs[h * N + m0 + b * TM + r] * ks[h]; }
      }
      const int8_t* kh = Kp + h * N * D;
      const pv_t* vh = V + h * N * D;
      for (size_t j = 0; j < N; j += TN) {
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
            for (size_t c = 0; c < KC; c++) {
#ifdef QRELOAD
              joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qt;
              joint_matrix_load(sg, qt, gp(Q8 + (h * N + m0 + b * TM) * D + c * 32), D);
              joint_matrix_mad(sg, s[b], qt, kb[c], s[b]);
#else
              joint_matrix_mad(sg, s[b], qa[b][c], kb[c], s[b]);
#endif
            }
          }
        }
        // a work-item owns one key (column) of a tile, its TM elements in row order: the softmax runs on the registers, SIMD across the sub-group
        float x[QB][TM], over = -1e30f;
        #pragma unroll
        for (size_t b = 0; b < QB; b++) {
          size_t i = 0; joint_matrix_apply(sg, s[b], [&](int32_t& e) { x[b][i] = (float)e * sc[b][i]; over = sycl::fmax(over, x[b][i] - m[b][i]); i++; });
        }
        const float top = reduce_over_group(sg, over, maximum<float>());
#ifdef SKIP
        if (top < SKIP) continue;   // every probability of the step under exp(SKIP) of its row's maximum: nothing FP16 can hold
#endif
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
            for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](acc_t& e) { e = acc_t((float)e * al[i]); i++; }); }
          }
        }
        #pragma unroll
        for (size_t b = 0; b < QB; b++) {
          joint_matrix_fill(sg, p[b], pv_t(0.0f));
          size_t i = 0; joint_matrix_apply(sg, p[b], [&](pv_t& e) { const float pr = EXPF(x[b][i] - m[b][i]); l[b][i] += pr; e = (pv_t)pr; i++; });
        }
        #pragma unroll
        for (size_t t = 0; t < VT; t++) {
          joint_matrix<sub_group, pv_t, use::b, TN, 16, layout::row_major> vb;
          joint_matrix_load(sg, vb, gp(vh + j * D + t * 16), D);
          #pragma unroll
          for (size_t b = 0; b < QB; b++) joint_matrix_mad(sg, o[b][t], p[b], vb, o[b][t]);
        }
      }
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {
        float* out = O + (h * N + m0 + b * TM) * D;
        float inv[TM];
        #pragma unroll
        for (size_t r = 0; r < TM; r++) inv[r] = 1.0f / reduce_over_group(sg, l[b][r], plus<float>());
        #pragma unroll
        for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](acc_t& e) { out[i * D + t * 16 + col] = (float)e * inv[i]; i++; }); }
      }
    });
  });
}

int main(int argc, char** argv) {
  queue q{gpu_selector_v};
  auto run = [&](size_t H, size_t N, bool check, int reps) {
    std::mt19937 rng(1); std::uniform_int_distribution<int> u8(-127, 127); std::normal_distribution<float> nd(0, 1);
    std::vector<int8_t> hq(H * N * D), hk(H * N * D), hkp(H * N * D); std::vector<float> hqs(H * N), hks(H), ho(H * N * D); std::vector<pv_t> hv(H * N * D);
    for (auto& x : hq) x = (int8_t)u8(rng); for (auto& x : hk) x = (int8_t)u8(rng); for (auto& x : hv) x = pv_t(nd(rng));
    for (auto& x : hqs) x = LOGIT * (0.004f + 0.002f * std::abs(nd(rng))); for (auto& x : hks) x = 0.02f;   // logits of a few units: a peaked, not degenerate, softmax
    for (size_t h = 0; h < H; h++) for (size_t n = 0; n < N; n++) for (size_t d = 0; d < D; d++)
      hkp[h * N * D + (n / TN) * (D * TN) + (d / 4) * (TN * 4) + (n % TN) * 4 + d % 4] = hk[(h * N + n) * D + d];
    int8_t* Q8 = malloc_device<int8_t>(H * N * D, q); int8_t* Kp = malloc_device<int8_t>(H * N * D, q); pv_t* V = malloc_device<pv_t>(H * N * D, q);
    float* qs = malloc_device<float>(H * N, q); float* ks = malloc_device<float>(H, q); float* O = malloc_device<float>(H * N * D, q);
    q.memcpy(Q8, hq.data(), hq.size()); q.memcpy(Kp, hkp.data(), hkp.size()); q.memcpy(V, hv.data(), hv.size() * sizeof(pv_t));
    q.memcpy(qs, hqs.data(), hqs.size() * 4); q.memcpy(ks, hks.data(), hks.size() * 4); q.wait();
    attention(q, Q8, qs, Kp, ks, V, O, H, N).wait();
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) attention(q, Q8, qs, Kp, ks, V, O, H, N);
    q.wait();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / reps;
    std::cout << "H=" << H << " N=" << N << ": " << sec * 1e3 << " ms, " << 4.0 * N * N * H * D / sec / 1e12 << " TFLOPS";
    if (check) {
      q.memcpy(ho.data(), O, ho.size() * 4).wait();
      double worst = 0, sumerr = 0, sumref = 0; std::vector<double> s(N), ref(D);
      for (size_t h = 0; h < H; h++) for (size_t i = 0; i < N; i += 37) {
        double mxv = -1e300;
        for (size_t n = 0; n < N; n++) { long acc = 0; for (size_t d = 0; d < D; d++) acc += (int)hq[(h * N + i) * D + d] * (int)hk[(h * N + n) * D + d]; s[n] = acc * (double)hqs[h * N + i] * hks[h]; mxv = std::max(mxv, s[n]); }
        double z = 0; for (size_t n = 0; n < N; n++) { s[n] = std::exp(s[n] - mxv); z += s[n]; }
        std::fill(ref.begin(), ref.end(), 0.0);
        for (size_t n = 0; n < N; n++) for (size_t d = 0; d < D; d++) ref[d] += s[n] / z * (float)hv[(h * N + n) * D + d];
        for (size_t d = 0; d < D; d++) { double e = std::abs(ref[d] - ho[(h * N + i) * D + d]); worst = std::max(worst, e); sumerr += e; sumref += std::abs(ref[d]); }
      }
      std::cout << " | rel L1 " << sumerr / sumref << ", worst abs " << worst;
    }
    std::cout << "\n";
    free(Q8, q); free(Kp, q); free(V, q); free(qs, q); free(ks, q); free(O, q);
  };
  run(2, 4032, true, 2);
  run(8, 28800, false, 3);
}
