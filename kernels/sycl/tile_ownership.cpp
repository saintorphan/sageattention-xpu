#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <iostream>
#include <vector>
using namespace sycl;
using namespace sycl::ext::oneapi::experimental::matrix;
namespace ixm = sycl::ext::intel::experimental::matrix;
constexpr size_t SG = 16;
int main() {
  queue q{gpu_selector_v};
  int* buf = malloc_shared<int>(SG * 64 * 3, q);
  for (size_t i = 0; i < SG * 64 * 3; i++) buf[i] = -1;
  q.parallel_for(nd_range<1>({SG}, {SG}), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
    sub_group sg = it.get_sub_group(); const size_t w = it.get_local_id(0);
    joint_matrix<sub_group, uint8_t, use::a, 8, 32, layout::row_major> a; joint_matrix_fill(sg, a, uint8_t(0));
    { size_t i = 0; ixm::joint_matrix_apply(sg, a, [&](uint8_t&, size_t r, size_t c) { buf[w * 64 + i] = (int)(r * 100 + c); i++; }); }
    joint_matrix<sub_group, int32_t, use::accumulator, 8, 16> s; joint_matrix_fill(sg, s, 0);
    { size_t i = 0; ixm::joint_matrix_apply(sg, s, [&](int32_t&, size_t r, size_t c) { buf[SG * 64 + w * 64 + i] = (int)(r * 100 + c); i++; }); }
    joint_matrix<sub_group, int8_t, use::a, 8, 32, layout::row_major> a2; joint_matrix_fill(sg, a2, int8_t(0));
    { size_t i = 0; ixm::joint_matrix_apply(sg, a2, [&](int8_t&, size_t r, size_t c) { buf[2 * SG * 64 + w * 64 + i] = (int)(r * 100 + c); i++; }); }
  }).wait();
  const char* names[3] = {"u8 a 8x32", "i32 acc 8x16", "i8 a 8x32"};
  for (int k = 0; k < 3; k++) { std::cout << names[k] << "\n"; for (size_t w : {0, 1, 15}) { std::cout << "  wi " << w << ":"; for (size_t i = 0; i < 64 && buf[k * SG * 64 + w * 64 + i] >= 0; i++) std::cout << " " << buf[k * SG * 64 + w * 64 + i]; std::cout << "\n"; } }
}
