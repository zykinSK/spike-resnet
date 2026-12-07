#!/usr/bin/env bash
# Statistical flat profile on one complete prediction. Reuse the benchmark objects.
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
export PATH="$root/work/tools/usr/bin:$PATH"
cd work/build/spike
g++ -pg -Wl,--export-dynamic -o ../spike-profile spike.o libspike_main.a libriscv.a libdisasm.a libsoftfloat.a libfesvr.a libfdt.a -lpthread
cd ..
for mode in fp32 fp8_acc; do
  mkdir -p "profile-$mode"
  (cd "profile-$mode" && SPIKE_APPROX_FMA=$mode ../spike-profile --isa=rv64gc -m32 ../network.elf 1 >logits.bin && LC_ALL=C gprof -bp ../spike-profile gmon.out > "$root/results/formats/profile-$mode.txt")
done
