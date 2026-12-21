// sageattention-xpu: fused attention on the XMX units, all three products in INT8.
// scores = (INT8 Q) x (INT8 K)^T, online softmax in FP32, output = (UINT8 P) x (INT8 V) accumulated in INT32.
// P is quantized to 8 bits relative to the running row maximum with error diffusion along the keys, so the weight of a row is kept
// (keys under 1/510 of the maximum are not dropped: their mass lands on one key in every few).
// One sub-group computes QB blocks of TM query rows of one head against all keys, TS keys at a step.
#ifndef QB
#define QB 2
#endif
#ifndef EXPF
#define EXPF sycl::native::exp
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
constexpr size_t SG = 16, TM = 8, TN = 16, TS = 32, D = 128, KC = D / 32, VT = D / 16;
template <typename T> static inline auto gp(T* p) { return address_space_cast<access::address_space::global_space, access::decorated::no>(p); }

// Q8 (H, N, D) INT8, a scale per row qs (H, N). Kp (H, N / TN, KC, 8, TN * 4): XMX-packed tiles of each TN keys, a scale per head ks (H).
// Vp (H, N / TS, VT, 8, 64): XMX-packed INT8 tiles of each TS keys by 16 dims, keys in the order j, j + 16, j + 1, j + 17, ... (a
// work-item owns key w of both score tiles of a step and columns 2w, 2w + 1 of the 8 x 32 probability tile); a scale per head and
// dim vs (H, D). O (H, N, D) FP32.
event attention(queue& q, const int8_t* Q8, const float* qs, const int8_t* Kp, const float* ks, const int8_t* Vp, const float* vs, float* O, size_t H, size_t N) {
  const size_t blocks = N / (TM * QB);
  return q.parallel_for(nd_range<2>({H * blocks, SG}, {1, SG}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
    sub_group sg = it.get_sub_group();
    const size_t g = it.get_global_id(0), h = g / blocks, m0 = (g % blocks) * TM * QB, col = it.get_local_id(1);
#ifndef QRELOAD
    joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qa[QB][KC];
#endif
    joint_matrix<sub_group, int32_t, use::accumulator, TM, TN> o[QB][VT];
    float m[QB][TM], l[QB][TM], sc[QB][TM], carry[QB][TM];
    #pragma unroll
    for (size_t b = 0; b < QB; b++) {
#ifndef QRELOAD
      #pragma unroll
      for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, qa[b][c], gp(Q8 + (h * N + m0 + b * TM) * D + c * 32), D);
#endif
      #pragma unroll
      for (size_t t = 0; t < VT; t++) joint_matrix_fill(sg, o[b][t], 0);
      #pragma unroll
      for (size_t r = 0; r < TM; r++) { m[b][r] = -1e30f; l[b][r] = 0.0f; carry[b][r] = 0.0f; sc[b][r] = qs[h * N + m0 + b * TM + r] * ks[h]; }
    }
    const int8_t* kh = Kp + h * N * D;
    const int8_t* vh = Vp + h * N * D;
    for (size_t j = 0; j < N; j += TS) {
      joint_matrix<sub_group, int32_t, use::accumulator, TM, TN> s[QB][2];
      joint_matrix<sub_group, uint8_t, use::a, TM, TS, layout::row_major> p[QB];
      #pragma unroll
      for (size_t e = 0; e < 2; e++) {
        joint_matrix<sub_group, int8_t, use::b, 32, TN, layout::ext_intel_packed> kb[KC];
        #pragma unroll
        for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, kb[c], gp(kh + (j / TN + e) * (D * TN) + c * 8 * TN * 4), TN * 4);
        #pragma unroll
        for (size_t b = 0; b < QB; b++) {
          joint_matrix_fill(sg, s[b][e], 0);
          #pragma unroll
          for (size_t c = 0; c < KC; c++) {
#ifdef QRELOAD
            joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qt;
            joint_matrix_load(sg, qt, gp(Q8 + (h * N + m0 + b * TM) * D + c * 32), D);
            joint_matrix_mad(sg, s[b][e], qt, kb[c], s[b][e]);
#else
            joint_matrix_mad(sg, s[b][e], qa[b][c], kb[c], s[b][e]);
#endif
          }
        }
      }
      #pragma unroll
      for (size_t b = 0; b < QB; b++) {  // a work-item owns key w of each score tile, its TM elements in row order
        float x[2][TM], nm[TM]; bool grew = false;
        #pragma unroll
        for (size_t e = 0; e < 2; e++) { size_t i = 0; joint_matrix_apply(sg, s[b][e], [&](int32_t& v) { x[e][i] = (float)v * sc[b][i]; i++; }); }
        #pragma unroll
        for (size_t r = 0; r < TM; r++) {
          nm[r] = sycl::fmax(m[b][r], reduce_over_group(sg, sycl::fmax(x[0][r], x[1][r]), maximum<float>()));
          grew = grew || nm[r] > m[b][r];
        }
        if (grew) {  // the same for every work-item: m comes from group reductions
          float al[TM];
          #pragma unroll
          for (size_t r = 0; r < TM; r++) { al[r] = sycl::exp(m[b][r] - nm[r]); l[b][r] *= al[r]; m[b][r] = nm[r]; }
          #pragma unroll
          for (size_t t = 0; t < VT; t++) { size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](int32_t& v) { v = (int32_t)sycl::rint((float)v * al[i]); i++; }); }
        }
        joint_matrix_fill(sg, p[b], uint8_t(0));
        { size_t i = 0; joint_matrix_apply(sg, p[b], [&](uint8_t& v) {   // elements (row i / 2, column 2w + i % 2)
            const size_t r = i / 2, e = i % 2;
            const float want = EXPF(x[e][r] - m[b][r]) * 255.0f + carry[b][r];
            const float got = sycl::clamp(sycl::floor(want + 0.5f), 0.0f, 255.0f);
            carry[b][r] = want - got; l[b][r] += got; v = (uint8_t)got; i++; }); }
      }
      #pragma unroll
      for (size_t t = 0; t < VT; t++) {
        joint_matrix<sub_group, int8_t, use::b, TS, 16, layout::ext_intel_packed> vb;
        joint_matrix_load(sg, vb, gp(vh + (j / TS) * (TS * D) + t * 512), 64);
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
      for (size_t t = 0; t < VT; t++) { const float vsc = vs[h * D + t * 16 + col]; size_t i = 0; joint_matrix_apply(sg, o[b][t], [&](int32_t& v) { out[i * D + t * 16 + col] = (float)v * vsc * inv[i]; i++; }); }
    }
  });
}

int main(int argc, char** argv) {
  queue q{gpu_selector_v};
  auto run = [&](size_t H, size_t N, bool check, int reps, float logit) {
    std::mt19937 rng(1); std::uniform_int_distribution<int> u8(-127, 127); std::normal_distribution<float> nd(0, 1);
    std::vector<int8_t> hq(H * N * D), hk(H * N * D), hkp(H * N * D), hvq(H * N * D), hvp(H * N * D); std::vector<float> hqs(H * N), hks(H), hvs(H * D, 0.0f), ho(H * N * D), hv(H * N * D);
    for (auto& x : hq) x = (int8_t)u8(rng); for (auto& x : hk) x = (int8_t)u8(rng); for (auto& x : hv) x = nd(rng);
    for (auto& x : hqs) x = logit * (0.004f + 0.002f * std::abs(nd(rng))); for (auto& x : hks) x = 0.02f;
    for (size_t h = 0; h < H; h++) for (size_t n = 0; n < N; n++) for (size_t d = 0; d < D; d++) {
      hkp[h * N * D + (n / TN) * (D * TN) + (d / 4) * (TN * 4) + (n % TN) * 4 + d % 4] = hk[(h * N + n) * D + d];
      hvs[h * D + d] = std::max(hvs[h * D + d], std::abs(hv[(h * N + n) * D + d]) / 127.0f);
    }
    for (size_t h = 0; h < H; h++) for (size_t n = 0; n < N; n++) for (size_t d = 0; d < D; d++) {
      const int8_t v = (int8_t)std::lrint(hv[(h * N + n) * D + d] / hvs[h * D + d]); hvq[(h * N + n) * D + d] = v;
      const size_t w = (n % TS) % 16, e = (n % TS) / 16, k = 2 * w + e;      // key j + w + 16 e is row k of the B tile
      hvp[h * N * D + (n / TS) * (TS * D) + (d / 16) * 512 + (k / 4) * 64 + (d % 16) * 4 + k % 4] = v;
    }
    int8_t* Q8 = malloc_device<int8_t>(H * N * D, q); int8_t* Kp = malloc_device<int8_t>(H * N * D, q); int8_t* Vp = malloc_device<int8_t>(H * N * D, q);
    float* qs = malloc_device<float>(H * N, q); float* ks = malloc_device<float>(H, q); float* vs = malloc_device<float>(H * D, q); float* O = malloc_device<float>(H * N * D, q);
    q.memcpy(Q8, hq.data(), hq.size()); q.memcpy(Kp, hkp.data(), hkp.size()); q.memcpy(Vp, hvp.data(), hvp.size());
    q.memcpy(qs, hqs.data(), hqs.size() * 4); q.memcpy(ks, hks.data(), hks.size() * 4); q.memcpy(vs, hvs.data(), hvs.size() * 4); q.wait();
    attention(q, Q8, qs, Kp, ks, Vp, vs, O, H, N).wait();
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) attention(q, Q8, qs, Kp, ks, Vp, vs, O, H, N);
    q.wait();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / reps;
    std::cout << "H=" << H << " N=" << N << ": " << sec * 1e3 << " ms, " << 4.0 * N * N * H * D / sec / 1e12 << " TFLOPS-equivalent";
    if (check) {
      q.memcpy(ho.data(), O, ho.size() * 4).wait();
      double e1 = 0, e2 = 0, sref = 0, eq = 0, peak = 0; std::vector<double> s(N), ref(D), refq(D); size_t rows = 0;
      for (size_t h = 0; h < H; h++) for (size_t i = 0; i < N; i += 37) {
        double mxv = -1e300;
        for (size_t n = 0; n < N; n++) { long acc = 0; for (size_t d = 0; d < D; d++) acc += (int)hq[(h * N + i) * D + d] * (int)hk[(h * N + n) * D + d]; s[n] = acc * (double)hqs[h * N + i] * hks[h]; mxv = std::max(mxv, s[n]); }
        double z = 0; for (size_t n = 0; n < N; n++) { s[n] = std::exp(s[n] - mxv); z += s[n]; }
        peak += 1.0 / z; rows++;
        std::fill(ref.begin(), ref.end(), 0.0); std::fill(refq.begin(), refq.end(), 0.0);
        for (size_t n = 0; n < N; n++) for (size_t d = 0; d < D; d++) { ref[d] += s[n] / z * hv[(h * N + n) * D + d]; refq[d] += s[n] / z * hvq[(h * N + n) * D + d] * hvs[h * D + d]; }
        for (size_t d = 0; d < D; d++) { const double o = ho[(h * N + i) * D + d]; e1 += std::abs(ref[d] - o); e2 += std::abs(refq[d] - o); eq += std::abs(ref[d] - refq[d]); sref += std::abs(ref[d]); }
      }
      std::cout << " | mean top weight " << peak / rows << " | rel L1 vs exact " << e1 / sref << " (INT8 V alone " << eq / sref << ", P quantization " << e2 / sref << ")";
    }
    std::cout << "\n";
    free(Q8, q); free(Kp, q); free(Vp, q); free(qs, q); free(ks, q); free(vs, q); free(O, q);
  };
  run(2, 4032, true, 2, 1.0f);     // peaked rows
  run(2, 4032, true, 2, 0.25f);    // diffuse rows: most weights far below the maximum
  run(2, 4032, true, 2, 3.0f);     // nearly one-hot rows
  run(8, 28800, false, 3, 1.0f);
}
