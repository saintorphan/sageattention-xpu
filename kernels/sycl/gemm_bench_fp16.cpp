// joint_matrix GEMM throughput on the XMX units: INT8 (A m x k, B k x n packed) and FP16, one accumulator tile per sub-group
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <chrono>
#include <iostream>
#include <cstdlib>
using namespace sycl;
using namespace sycl::ext::oneapi::experimental::matrix;
#ifndef SGSZ
#define SGSZ 16
#endif
constexpr size_t SG = SGSZ;

template <size_t TM, size_t TK, size_t TN, size_t RN>   // RN: accumulator tiles along N per sub-group
double int8_gemm(queue& q, size_t M, size_t K, size_t N, int reps, long long* check) {
  int8_t* A = malloc_device<int8_t>(M * K, q); int8_t* B = malloc_device<int8_t>(K * N, q); int32_t* C = malloc_device<int32_t>(M * N, q);
  q.fill(A, int8_t(1), M * K).wait(); q.fill(B, int8_t(2), K * N).wait();   // B packed: (K/4) rows of N*4
  auto run = [&]() {
    return q.parallel_for(nd_range<2>({M / TM, N / (TN * RN) * SG}, {1, SG}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
      sub_group sg = it.get_sub_group();
      const size_t m0 = it.get_global_id(0) * TM, n0 = (it.get_global_id(1) - it.get_local_id(1)) / SG * TN * RN;
      joint_matrix<sub_group, int8_t, use::a, TM, TK, layout::row_major> a;
      joint_matrix<sub_group, int8_t, use::b, TK, TN, layout::ext_intel_packed> b;
      joint_matrix<sub_group, int32_t, use::accumulator, TM, TN> c[RN];
      for (size_t r = 0; r < RN; r++) joint_matrix_fill(sg, c[r], 0);
      auto pa = address_space_cast<access::address_space::global_space, access::decorated::no>(A);
      auto pb = address_space_cast<access::address_space::global_space, access::decorated::no>(B);
      auto pc = address_space_cast<access::address_space::global_space, access::decorated::no>(C);
      for (size_t k = 0; k < K; k += TK) {
        joint_matrix_load(sg, a, pa + m0 * K + k, K);
        for (size_t r = 0; r < RN; r++) {
          joint_matrix_load(sg, b, pb + (k / 4) * (N * 4) + (n0 + r * TN) * 4, N * 4);
          joint_matrix_mad(sg, c[r], a, b, c[r]);
        }
      }
      for (size_t r = 0; r < RN; r++) joint_matrix_store(sg, c[r], pc + m0 * N + n0 + r * TN, N, layout::row_major);
    });
  };
  run().wait();
  auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; i++) run();
  q.wait();
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / reps;
  int32_t probe[2]; q.memcpy(probe, C + (M - 1) * N + N - 2, sizeof probe).wait(); *check = probe[1];
  free(A, q); free(B, q); free(C, q);
  return 2.0 * M * K * N / s / 1e12;
}

template <size_t TM, size_t TK, size_t TN, size_t RN>
double fp16_gemm(queue& q, size_t M, size_t K, size_t N, int reps, float* check) {
  half* A = malloc_device<half>(M * K, q); half* B = malloc_device<half>(K * N, q); half* C = malloc_device<half>(M * N, q);
  q.fill(A, half(0.5f), M * K).wait(); q.fill(B, half(0.015625f), K * N).wait();
  auto run = [&]() {
    return q.parallel_for(nd_range<2>({M / TM, N / (TN * RN) * SG}, {1, SG}), [=](nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
      sub_group sg = it.get_sub_group();
      const size_t m0 = it.get_global_id(0) * TM, n0 = (it.get_global_id(1) - it.get_local_id(1)) / SG * TN * RN;
      joint_matrix<sub_group, half, use::a, TM, TK, layout::row_major> a;
      joint_matrix<sub_group, half, use::b, TK, TN, layout::row_major> b;
      joint_matrix<sub_group, half, use::accumulator, TM, TN> c[RN];
      for (size_t r = 0; r < RN; r++) joint_matrix_fill(sg, c[r], half(0.0f));
      auto pa = address_space_cast<access::address_space::global_space, access::decorated::no>(A);
      auto pb = address_space_cast<access::address_space::global_space, access::decorated::no>(B);
      auto pc = address_space_cast<access::address_space::global_space, access::decorated::no>(C);
      for (size_t k = 0; k < K; k += TK) {
        joint_matrix_load(sg, a, pa + m0 * K + k, K);
        for (size_t r = 0; r < RN; r++) {
          joint_matrix_load(sg, b, pb + k * N + n0 + r * TN, N);
          joint_matrix_mad(sg, c[r], a, b, c[r]);
        }
      }
      for (size_t r = 0; r < RN; r++) joint_matrix_store(sg, c[r], pc + m0 * N + n0 + r * TN, N, layout::row_major);
    });
  };
  run().wait();
  auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; i++) run();
  q.wait();
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / reps;
  { half hc; q.memcpy(&hc, C + (M - 1) * N + N - 1, sizeof(half)).wait(); *check = (float)hc; }
  free(A, q); free(B, q); free(C, q);
  return 2.0 * M * K * N / s / 1e12;
}

int main() {
  queue q{gpu_selector_v};
  std::cout << q.get_device().get_info<info::device::name>() << "\n";
  long long ci; float cf;
  struct S { size_t M, K, N; const char* what; } shapes[] = {{8192, 4096, 8192, "square GEMM"}, {16384, 16384, 128, "value product (N = head dim)"}, {16384, 5376, 4096, "linear layer"}};
  for (auto& s : shapes) {
    std::cout << s.what << " " << s.M << " x " << s.K << " x " << s.N << "\n";
    std::cout << "  FP16 8x16x16 x1: " << fp16_gemm<8, 16, 16, 1>(q, s.M, s.K, s.N, 3, &cf) << " TFLOPS (check " << cf << " = " << s.K / 128.0 << ")\n";
    std::cout << "  FP16 8x16x16 x4: " << fp16_gemm<8, 16, 16, 4>(q, s.M, s.K, s.N, 3, &cf) << " TFLOPS (check " << cf << ")\n";
    std::cout << "  FP16 16x16x16 x2: " << fp16_gemm<16, 16, 16, 2>(q, s.M, s.K, s.N, 3, &cf) << " TFLOPS (check " << cf << ")\n";
    std::cout << "  FP16 32x16x64 x1: " << fp16_gemm<32, 16, 64, 1>(q, s.M, s.K, s.N, 3, &cf) << " TFLOPS (check " << cf << ")\n";
    std::cout << "  FP16 32x32x64 x1: " << fp16_gemm<32, 32, 64, 1>(q, s.M, s.K, s.N, 3, &cf) << " TFLOPS (check " << cf << ")\n";
    std::cout << "  FP16 32x32x64 x2: " << fp16_gemm<32, 32, 64, 2>(q, s.M, s.K, s.N, 3, &cf) << " TFLOPS (check " << cf << ")\n";
  }
}
