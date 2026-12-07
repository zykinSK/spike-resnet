#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p work/trends
root=$PWD
g++ -std=c++11 -O2 -fPIC -Iwork/src/spike/softfloat -c src/spike/approx_fma.cc -o work/trends/sr.o
(cd work/build/spike && g++ -Wl,--export-dynamic -o "$root/work/trends/spike-sr" spike.o "$root/work/trends/sr.o" libspike_main.a libriscv.a libdisasm.a libsoftfloat.a libfesvr.a libfdt.a -lpthread)
g++ -std=c++11 -O3 -march=native -fPIC -shared src/host/stochastic.cpp -o work/trends/sr.so
scripts/build/build-guest.sh sum-ones
export PATH="$PWD/work/tools/usr/bin:$PATH"
riscv64-unknown-elf-gcc -B"$PWD/work/tools/usr/lib/riscv64-unknown-elf/bin/" -march=rv64gc -mabi=lp64d -mcmodel=medany -msmall-data-limit=0 -mno-relax \
  -O3 -DORDERED_FMA -ffp-contract=fast -ffreestanding -nostdlib -Iwork/build -T src/guest/link.ld \
  src/guest/start.S src/guest/network.c work/build/blobs.S -o work/trends/ordered.elf
