#!/bin/bash
# dis.sh <source> <flags> : EU code of the kernel, opcode histogram of the loop body between the first and last dpas
source /opt/intel/oneapi/2026.2/oneapi-vars.sh >/dev/null 2>&1
D=/tmp/dis_work; rm -rf $D; mkdir -p $D; cd $D
icpx -fsycl -O3 $2 /tmp/$1 -o k 2>&1 | grep error | head -3
SYCL_DUMP_IMAGES=1 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 60 ./k > /dev/null 2>&1
SPV=$(ls -S *.spv | head -1)
ocloc compile -spirv_input -file $SPV -device bmg -options "-cl-intel-256-GRF-per-thread" -out_dir out -output k > log.txt 2>&1
ocloc disasm -file out/k_bmg.bin -device bmg -dump out/dis > /dev/null 2>&1
A=$(ls out/dis/.text.*.asm | head -1); cp "$A" /tmp/kernel.asm
grep -aE "grf_count|private_size|spill" out/dis/.ze_info | head -4
F=$(grep -n "dpas" /tmp/kernel.asm | head -1 | cut -d: -f1); L=$(grep -n "dpas" /tmp/kernel.asm | tail -1 | cut -d: -f1)
echo "total instr $(grep -cE '^\s+(\(|[a-z])' /tmp/kernel.asm), loop span lines $F..$L ($((L-F)))"
sed -n "${F},${L}p" /tmp/kernel.asm | sed -E 's/^\(W\)//; s/^\([^)]*\)//' | awk '{print $1}' | sort | uniq -c | sort -rn | head -24 | tr '\n' ';'
echo; echo "indirect/vx addressing: $(sed -n "${F},${L}p" /tmp/kernel.asm | grep -cE 'VxH|a0\.|\[a0')"
