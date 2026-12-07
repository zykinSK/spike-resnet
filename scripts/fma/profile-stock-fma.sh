#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/work/tools/usr/bin:$PATH"
mkdir -p work/extensions results/fma-optimization/pilot work/perftools
if [[ ! -x work/perftools/usr/bin/google-pprof || ! -f work/perftools/usr/lib/x86_64-linux-gnu/libprofiler.so.0 ]]; then
    (cd work/perftools && apt-get --print-uris download libgoogle-perftools4 google-perftools |
      while read -r url name size hash; do
        url=${url//\'/}
        curl -fsSL "${url/http:/https:}" -o "$name"
        echo "${hash#SHA512:}  $name" | sha512sum -c -
        dpkg-deb -x "$name" .
      done)
fi
build=work/build
exp=work/extensions
exe=$build/spike-stock
args=(--isa=rv64gc -m32)
"$exe" "${args[@]}" --dump-dts "$build/network.elf" | dtc -I dts -O dtb -o "$exp/guest.dtb"
# A precompiled DTB avoids inheriting the profiler in Spike's dtc child.
CPUPROFILE="$PWD/$exp/stock-cpu.prof" CPUPROFILE_FREQUENCY=250 TCMALLOC_STACKTRACE_METHOD=libunwind \
LD_PRELOAD="$PWD/work/perftools/usr/lib/x86_64-linux-gnu/libprofiler.so.0" \
  "$exe" "${args[@]}" --dtb="$exp/guest.dtb" "$build/network.elf" 2 >"$exp/profile-logits.bin"
pprof=work/perftools/usr/bin/google-pprof
"$pprof" --text --cum "$exe" "$exp/stock-cpu.prof" >results/fma-optimization/pilot/stock-profile.txt
"$pprof" --collapsed "$exe" "$exp/stock-cpu.prof" >"$exp/stacks.txt"
gzip -nc "$exp/stacks.txt" >results/fma-optimization/pilot/stock-stacks.txt.gz
