#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
g++ -std=c++11 -O2 -Iwork/src/spike/softfloat src/host/sr-cost.cpp src/spike/approx_fma.cc work/build/spike/libsoftfloat.a -o work/trends/sr-cost
{
    echo pair,mode,ns_per_fma,checksum
    for pair in {1..8}; do
        order=(fp8_acc fp8_sr)
        if ((pair%2)); then order=(fp8_sr fp8_acc); fi
        for mode in "${order[@]}"; do
            printf '%s,%s,' "$pair" "$mode"
            SPIKE_APPROX_FMA="$mode" SPIKE_SR_SEED=0 work/trends/sr-cost
        done
    done
} > results/stochastic-rounding/sr-cost.csv
