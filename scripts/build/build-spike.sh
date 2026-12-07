#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
export PATH="$root/work/tools/usr/bin:$PATH"
source_dir=${SPIKE_SOURCE:-$root/work/src/spike}
build_dir=${SPIKE_BUILD:-$root/work/build/spike}
mkdir -p "$build_dir"
cd "$build_dir"
if [[ ! -e Makefile ]]; then
  CFLAGS="-O2 -g0" CXXFLAGS="-O2 -g0" "$source_dir/configure" --without-boost --without-boost-asio --without-boost-regex
fi
# Compile just the scalar instruction groups used by the RV64GC workload.
make -j"${JOBS:-3}" 'riscv_insn_list=$(riscv_insn_ext_i) $(riscv_insn_ext_m) $(riscv_insn_ext_a) $(riscv_insn_ext_f) $(riscv_insn_ext_d) $(riscv_insn_ext_c) $(riscv_insn_priv)' spike
