#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <iostream>
using namespace sycl;
namespace mx = sycl::ext::oneapi::experimental::matrix;
static const char* tn(mx::matrix_type t) {
  switch (t) {
    case mx::matrix_type::bf16: return "bf16"; case mx::matrix_type::fp16: return "fp16"; case mx::matrix_type::tf32: return "tf32";
    case mx::matrix_type::fp32: return "fp32"; case mx::matrix_type::fp64: return "fp64"; case mx::matrix_type::sint8: return "sint8";
    case mx::matrix_type::sint16: return "sint16"; case mx::matrix_type::sint32: return "sint32"; case mx::matrix_type::sint64: return "sint64";
    case mx::matrix_type::uint8: return "uint8"; case mx::matrix_type::uint16: return "uint16"; case mx::matrix_type::uint32: return "uint32";
    case mx::matrix_type::uint64: return "uint64"; }
  return "?";
}
int main() {
  queue q{gpu_selector_v};
  auto d = q.get_device();
  std::cout << d.get_info<info::device::name>() << " | fp16 " << d.has(aspect::fp16) << " | matrix aspect " << d.has(aspect::ext_intel_matrix) << "\n";
  auto combos = d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
  std::cout << combos.size() << " combinations\n";
  for (auto& c : combos)
    std::cout << "A " << tn(c.atype) << " x B " << tn(c.btype) << " -> C " << tn(c.ctype) << " | max M " << c.max_msize << " K " << c.max_ksize << " N " << c.max_nsize
              << " | fixed M " << c.msize << " K " << c.ksize << " N " << c.nsize << "\n";
}
