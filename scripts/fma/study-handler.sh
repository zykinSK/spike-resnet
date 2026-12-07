#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p work/simulator-study results/fma-optimization/main
g++ -std=c++11 -O2 -Iwork/src/spike/softfloat src/host/handler-density.cpp src/spike/approx_fma.cc work/build/spike/libsoftfloat.a -o work/simulator-study/handler-density
env -u SPIKE_APPROX_FMA work/simulator-study/handler-density > results/fma-optimization/main/handler.csv
for mode in fp32 bf16 fp8; do
    SPIKE_APPROX_FMA="$mode" work/simulator-study/handler-density > "results/fma-optimization/main/handler-$mode.csv"
done
