#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/work/tools/usr/bin:$PATH"
rev=5d6a5a45bbd7f1065737ae48fda93f6a7dbf8381
src="$PWD/work/src/vector"
mkdir -p work/trends/vector
exec 9>work/trends/vector/build.lock
flock 9
if [[ ! -d $src/.git ]]; then
    git init "$src"
    git -C "$src" fetch --depth 1 https://github.com/riscv-software-src/riscv-isa-sim.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
git -C "$src" submodule update --init --depth 1
cd work/trends/vector
if [[ ! -f Makefile ]]; then
    CFLAGS="-O2 -g0" CXXFLAGS="-O2 -g0" "$src/configure" --without-boost --without-boost-asio --without-boost-regex
fi
# Spike registers overlapping encodings explicitly, including other extensions.
overlap=$(sed -nE 's/^DECLARE_OVERLAP_INSN(_RV64)?\(([^,]+),.*/\2/p' "$src/riscv/overlap_list.h" | tr '\n' ' ')
instructions='$(sort $(EXTRA_OVERLAP) $(riscv_insn_ext_i) $(riscv_insn_ext_c) $(riscv_insn_ext_f) $(riscv_insn_ext_d) $(riscv_insn_ext_m) $(riscv_insn_ext_a) $(riscv_insn_priv) $(riscv_insn_ext_bf16) vsetvli vle16_v vle32_v vse32_v vmv_v_x vfmacc_vv)'
if [[ $(cat insn-selection.txt 2>/dev/null || true) != "$rev $overlap $instructions" ]]; then
    rm -f insn_list.h
fi
make -j"${JOBS:-2}" EXTRA_OVERLAP="$overlap" "riscv_insn_list=$instructions" spike
printf '%s\n' "$rev $overlap $instructions" > insn-selection.txt
