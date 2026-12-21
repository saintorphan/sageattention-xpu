// sageattention-xpu, stage 1: fused attention on the XMX units through SYCL joint_matrix.
// scores = (INT8 Q) x (INT8 K)^T on XMX, online softmax in FP32, output = P (FP16) x V (FP16) on XMX with FP32 accumulation.
// One sub-group computes TM query rows of one head against all keys; the scores never leave registers.
#ifndef STAGE
#define STAGE 5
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
namespace ixm = sycl::ext::intel::experimental::matrix;
#ifndef EXPF
#define EXPF sycl::exp
#endif
#ifdef USE_BF16
using pv_t = sycl::ext::oneapi::bfloat16;
#else
using pv_t = sycl::half;
#endif
#ifdef ACC16
using acc_t = pv_t;
#else
using acc_t = float;
#endif
constexpr size_t SG = 16, TM = 8, TN = 16, D = 128, KC = D / 32, VT = D / 16;
template <typename T> static inline auto gp(T* p) { return address_space_cast<access::address_space::global_space, access::decorated::no>(p); }

// Q8 (H, N, D) INT8 with a scale per row qs (H, N); Kp: K^T of each head packed for XMX, (H, D/4, N*4), one scale per head ks (H);
// V (H, N, D) FP16; O (H, N, D) FP32
event attention(queue& q, const int8_t* Q8, const float* qs, const int8_t* Kp, const float* ks, const pv_t* V, float* O, size_t H, size_t N) {
  const size_t blocks = N / TM;
  return q.submit([&](handler& cgh) {
    local_accessor<int32_t, 1> ls_acc(TM * TN, cgh);       // one score tile
    local_accessor<pv_t, 1> lp_acc(TM * TN, cgh);          // its probabilities
    local_accessor<acc_t, 1> lo_acc(VT * TM * TN, cgh);    // the output accumulators, when they are rescaled or written
    cgh.parallel_for(nd_range<2>({H * blocks, SG}, {1, SG}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
      sub_group sg = it.get_sub_group();
      const size_t g = it.get_global_id(0), h = g / blocks, m0 = (g % blocks) * TM, col = it.get_local_id(1);
      auto ls = ls_acc.get_multi_ptr<access::decorated::no>(); auto lp = lp_acc.get_multi_ptr<access::decorated::no>(); auto lo = lo_acc.get_multi_ptr<access::decorated::no>();
      joint_matrix<sub_group, int8_t, use::a, TM, 32, layout::row_major> qa[KC];
      for (size_t c = 0; c < KC; c++) joint_matrix_load(sg, qa[c], gp(Q8 + (h * N + m0) * D + c * 32), D);
      joint_matrix<sub_group, acc_t, use::accumulator, TM, TN> o[VT];
      for (size_t t = 0; t < VT; t++) joint_matrix_fill(sg, o[t], acc_t(0.0f));
      float m[TM], l[TM], sc[TM];
      for (size_t r = 0; r < TM; r++) { m[r] = -1e30f; l[r] = 0.0f; sc[r] = qs[h * N + m0 + r] * ks[h]; }
      const int8_t* kh = Kp + h * N * D;                    // (N / TN, KC, 8, TN * 4): the packed tiles of each 16 keys, contiguous
      const pv_t* vh = V + h * N * D;
      for (size_t j = 0; j < N; j += TN) {
        joint_matrix<sub_group, int32_t, use::accumulator, TM, TN> s;
        joint_matrix_fill(sg, s, 0);
        for (size_t c = 0; c < KC; c++) {
          joint_matrix<sub_group, int8_t, use::b, 32, TN, layout::ext_intel_packed> kb;
          joint_matrix_load(sg, kb, gp(kh + (j / TN) * (D * TN) + c * 8 * TN * 4), TN * 4);
          joint_matrix_mad(sg, s, qa[c], kb, s);
        }
        joint_matrix_store(sg, s, ls, TN, layout::row_major);
        // each work-item owns one key (column) of the tile: SIMD across the sub-group
#if STAGE >= 3
        // each work-item owns one key (column) of the tile: SIMD across the sub-group
        float x[TM], nm[TM]; bool grew = false;
        for (size_t r = 0; r < TM; r++) {
          x[r] = (float)ls[r * TN + col] * sc[r];
          nm[r] = sycl::fmax(m[r], reduce_over_group(sg, x[r], maximum<float>()));
          grew = grew || nm[r] > m[r];
        }
        if (grew) {  // the same for every work-item: m comes from group reductions
          for (size_t t = 0; t < VT; t++) joint_matrix_store(sg, o[t], lo + t * TM * TN, TN, layout::row_major);
          for (size_t r = 0; r < TM; r++) {
            const float al = sycl::exp(m[r] - nm[r]);
            for (size_t t = 0; t < VT; t++) lo[(t * TM + r) * TN + col] = acc_t((float)lo[(t * TM + r) * TN + col] * al);
            l[r] *= al; m[r] = nm[r];
          }
          for (size_t t = 0; t < VT; t++) joint_matrix_load(sg, o[t], lo + t * TM * TN, TN, layout::row_major);
        }
        for (size_t r = 0; r < TM; r++) {
#if STAGE >= 4
          const float p = EXPF(x[r] - m[r]);
#else
          const float p = x[r] - m[r];
#endif
          lp[r * TN + col] = (pv_t)p;
          l[r] += p;                     // this work-item's keys only: summed over the sub-group at the end
        }
#endif
#if STAGE == 1
        continue;
#endif
        joint_matrix<sub_group, pv_t, use::a, TM, TN, layout::row_major> p;
        joint_matrix_load(sg, p, lp, TN);
        for (size_t t = 0; t < VT; t++) {
          joint_matrix<sub_group, pv_t, use::b, TN, 16, layout::row_major> vb;
          joint_matrix_load(sg, vb, gp(vh + j * D + t * 16), D);
          joint_matrix_mad(sg, o[t], p, vb, o[t]);
        }
      }
      for (size_t t = 0; t < VT; t++) joint_matrix_store(sg, o[t], lo + t * TM * TN, TN, layout::row_major);
      float* out = O + (h * N + m0) * D;
      for (size_t r = 0; r < TM; r++) {
        const float inv = 1.0f / reduce_over_group(sg, l[r], plus<float>());
        for (size_t t = 0; t < VT; t++) out[r * D + t * 16 + col] = (float)lo[(t * TM + r) * TN + col] * inv;
      }
    });
  });
}

int main(int argc, char** argv) {
  queue q{gpu_selector_v};
  std::cout << q.get_device().get_info<info::device::name>() << "\n";
  auto run = [&](size_t H, size_t N, bool check, int reps) {
    std::mt19937 rng(1); std::uniform_int_distribution<int> u8(-127, 127); std::normal_distribution<float> nd(0, 1);
    std::vector<int8_t> hq(H * N * D), hk(H * N * D), hkp(H * N * D); std::vector<float> hqs(H * N), hks(H), ho(H * N * D); std::vector<pv_t> hv(H * N * D);
    for (auto& x : hq) x = (int8_t)u8(rng); for (auto& x : hk) x = (int8_t)u8(rng); for (auto& x : hv) x = pv_t(nd(rng));
    for (auto& x : hqs) x = 0.004f + 0.002f * std::abs(nd(rng)); for (auto& x : hks) x = 0.02f;   // logits of a few units: a peaked, not degenerate, softmax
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
    std::cout << "H=" << H << " N=" << N << ": " << sec * 1e3 << " ms, " << 4.0 * N * N * H * D / sec / 1e12 << " T(FL)OPS";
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
      std::cout << " | vs float64 reference: rel L1 " << sumerr / sumref << ", worst abs " << worst;
    }
    std::cout << "\n";
    free(Q8, q); free(Kp, q); free(V, q); free(qs, q); free(ks, q); free(O, q);
  };
  run(2, 4096, STAGE == 5, 3);
  run(4, 16384, false, 3);
  if (STAGE == 5) run(8, 29008, false, 2);
}
