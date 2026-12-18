#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
NVCC="${NVCC:-nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_86}"

mkdir -p "$SCRIPT_DIR/runtime"
echo "[InstantGR] Compiling with ${NVCC} (arch=${CUDA_ARCH})..."
(
  cd "$SCRIPT_DIR/src"
  "$NVCC" main.cpp -o "$SCRIPT_DIR/runtime/GR" \
    -std=c++17 -x cu -Xptxas -O3 -Xcompiler -O3 -Xcompiler -fopenmp -O3 -w \
    -gencode=arch=compute_80,code=sm_80 \
    -gencode=arch=compute_86,code=sm_86 \
    -rdc=true
)
echo "[InstantGR] Built: $SCRIPT_DIR/runtime/GR"
