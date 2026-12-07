#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p work/e5 results/e5m2
scripts/accumulation/build-sr.sh
scripts/build/build-guest.sh block-check
scripts/build/build-guest.sh fma-study
export PATH="$PWD/work/tools/usr/bin:$PATH"
riscv64-unknown-elf-gcc -B"$PWD/work/tools/usr/lib/riscv64-unknown-elf/bin/" \
  -march=rv64gc -mabi=lp64d -mcmodel=medany -msmall-data-limit=0 -mno-relax \
  -O3 -DORDERED_FMA -DBLOCK_SIZE=8 -ffp-contract=fast -ffreestanding -nostdlib \
  -Iwork/build -T src/guest/link.ld src/guest/start.S src/guest/network.c work/build/blobs.S -o work/e5/block8.elf
