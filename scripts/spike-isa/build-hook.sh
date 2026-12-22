#!/usr/bin/env bash
# Relink a single handler on the exact same core as the custom instructions.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=$PWD/work/src/vector
build=$PWD/work/trends/vector
stage=$PWD/work/spike-isa
mkdir -p "$stage/insns"
test "$(git -C "$src" rev-parse HEAD)" = 5d6a5a45bbd7f1065737ae48fda93f6a7dbf8381
includes=(-iquote "$build" -iquote "$src" -iquote "$PWD/src/spike")
for sub in fesvr riscv disasm customext fdt softfloat spike_main spike_dasm berkeley-softfloat-3/source/include berkeley-softfloat-3/source/RISCV; do
    includes+=(-iquote "$src/$sub")
done
sed 's/f32_mulAdd(/approx_fma(/' "$src/riscv/insns/fmadd_s.h" > "$stage/insns/fmadd_s.h"
grep -q 'approx_fma(' "$stage/insns/fmadd_s.h"
sed '/#include "insn_template.h"/a extern float32_t approx_fma(float32_t,float32_t,float32_t);' "$build/fmadd_s.cc" > "$stage/fmadd_s.cc"
g++ -std=c++20 -O2 -g0 -fPIC "${includes[@]}" -c "$stage/fmadd_s.cc" -o "$stage/fmadd_s.o"
g++ -std=c++20 -O2 -g0 -fPIC "${includes[@]}" -c src/spike/approx_fma.cc -o "$stage/approx_fma.o"
cd "$build"
g++ -Wl,--export-dynamic -o "$stage/spike-hook" extension.o spike.o "$stage/fmadd_s.o" "$stage/approx_fma.o" \
    libspike_main.a libriscv.a libdisasm.a libsoftfloat.a libfesvr.a libfdt.a -lpthread
