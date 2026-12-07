#!/usr/bin/env bash
# Two matched links differing only in the arithmetic used in fmadd.s.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
src=$root/work/src/spike
build=$root/work/build/spike
exp=$root/work/extensions
mkdir -p "$exp"
includes=(-I"$build" -I"$src" -I"$root/src/spike")
for sub in fesvr riscv disasm customext fdt softfloat spike_main spike_dasm; do includes+=(-I"$src/$sub"); done
for mode in baseline zero counted; do
  stage="$exp/$mode"
  mkdir -p "$stage/insns"
  git -C "$src" show 530af85d83781a3dae31a4ace84a573ec255fefa:riscv/insns/fmadd_s.h > "$stage/insns/fmadd_s.h"
  cp "$build/fmadd_s.cc" "$stage/fmadd_s.cc"
  if [[ $mode != baseline ]]; then
    sed -i '1i#include "zero-fma.h"' "$stage/fmadd_s.cc"
    sed -i 's/f32_mulAdd(/zero_fma(/' "$stage/insns/fmadd_s.h"
  fi
  if [[ $mode == counted ]]; then
    sed -i '1i#include "count-zero-fma.h"' "$stage/fmadd_s.cc"
    sed -i 's/zero_fma(/count_zero_fma(/' "$stage/insns/fmadd_s.h"
  fi
  g++ -std=c++11 -O2 -g0 -fPIC "${includes[@]}" -c "$stage/fmadd_s.cc" -o "$stage/fmadd_s.o"
  (cd "$build" && g++ -Wl,--export-dynamic -o "$exp/spike-$mode" spike.o "$stage/fmadd_s.o" libspike_main.a libriscv.a libdisasm.a libsoftfloat.a libfesvr.a libfdt.a -lpthread)
done
