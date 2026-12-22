#!/bin/bash
# build.sh : compile the SYCL kernel library next to the Python package (needs Intel oneAPI DPC++ 2026.2, the runtime PyTorch XPU ships with)
set -e
cd "$(dirname "$0")/.."
source /opt/intel/oneapi/2026.2/oneapi-vars.sh >/dev/null 2>&1 || true
icpx -fsycl -O3 -fPIC -shared kernels/sycl/sage_xpu.cpp kernels/sycl/veda_attend.cpp -o src/sageattention_xpu/libsage_xpu.so
echo "built src/sageattention_xpu/libsage_xpu.so"
