#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PATH="$PWD/work/tools/usr/bin:$PATH"
mkdir -p work/build
target=${1:-dot}
source_file=$target
extra=()
if [[ $target == dot-speed ]]; then source_file=dot; extra+=(-DDOT_REPEAT=1024); fi
if [[ $target == network ]]; then extra+=(work/build/blobs.S); fi
riscv64-unknown-elf-gcc -B"$PWD/work/tools/usr/lib/riscv64-unknown-elf/bin/" -march=rv64gc -mabi=lp64d -mcmodel=medany -msmall-data-limit=0 -mno-relax \
  -O3 -ffp-contract=fast -ffreestanding -nostdlib -Iwork/build -T src/guest/link.ld \
  src/guest/start.S "src/guest/$source_file.c" "${extra[@]}" -o "work/build/$target.elf"
riscv64-unknown-elf-objdump -d "work/build/$target.elf" > "work/build/$target.asm"
