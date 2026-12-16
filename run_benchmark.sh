#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source "${1:-benchmark.env}"
export CUDA_BLOCK_SIZE

if [[ ! -f photo.raw ]]; then
    echo "Generate photo.raw using the notebook before running this script." >&2
    exit 1
fi

nvcc -std=c++17 -O2 -Xcompiler=-fopenmp \
    blur_cpu.cpp blur_cuda.cu benchmark_blur.cpp -o benchmark_blur

printf '%s %s\n' "$WIDTH" "$HEIGHT" | ./benchmark_blur
