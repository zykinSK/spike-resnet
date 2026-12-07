#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/work/tools/usr/bin:$PATH"
exp=work/extensions
out=results/fma-optimization/pilot
mkdir -p "$out" "$exp"
g++ -std=c++11 -O2 -Iwork/src/spike/softfloat tests/zero-fma.cpp work/build/spike/libsoftfloat.a -o "$exp/test-zero"
"$exp/test-zero" >"$out/fma-timing.csv" 2>"$out/fma-validation.txt"
scripts/build/build-guest.sh fma-flags
for mode in stock baseline zero; do
  exe="$exp/spike-$mode"
  if [[ $mode == stock ]]; then exe=work/build/spike-stock; fi
  "$exe" --isa=rv64gc -m32 work/build/fma-flags.elf > "$exp/fcsr-$mode.bin"
done
cmp "$exp/fcsr-stock.bin" "$exp/fcsr-baseline.bin"
cmp "$exp/fcsr-stock.bin" "$exp/fcsr-zero.bin"
test "$(wc -c < "$exp/fcsr-zero.bin")" -eq 15360
"$exp/spike-counted" --isa=rv64gc -m32 work/build/network.elf 2 >"$exp/counted.bin" 2>"$out/zero-coverage.csv"
