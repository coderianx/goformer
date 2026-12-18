#!/usr/bin/env bash
# Regenerates cuda_kernels.ptx from cuda_kernels.cu.
#
# The generated PTX is committed to the repository, so normal builds and users
# do not need a CUDA toolkit, nvcc, clang or llvm. Run this script only when
# cuda_kernels.cu changes.
#
# Usage:
#   scripts/gen-cuda-ptx.sh
#
# Environment:
#   CUDA_PATH  Optional path to a CUDA toolkit-style tree that contains
#              include/ (cuda_runtime.h, cuda.h, crt/...) and
#              nvvm/libdevice/libdevice.10.bc. Defaults to /usr/local/cuda.
#   NVCC       Optional path to nvcc. If available, nvcc is preferred.
#   CLANG      Optional clang++ binary (default: clang++). Used with llc when
#              nvcc is not available.
set -euo pipefail

cd "$(dirname "$0")/.."
OUT=cuda_kernels.ptx
SRC=cuda_kernels.cu

if command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then
  echo "Using nvcc to generate $OUT"
  "${NVCC:-nvcc}" -ptx -arch=sm_80 -O3 "$SRC" -o "$OUT"
  exit 0
fi

CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}
CLANG=${CLANG:-clang++}
LLC=${LLC:-llc}
WRAPPER=${CUDA_WRAPPER:-}

if [ ! -d "$CUDA_PATH/include" ] || [ ! -f "$CUDA_PATH/nvvm/libdevice/libdevice.10.bc" ]; then
  echo "error: CUDA_PATH=$CUDA_PATH does not look like a CUDA tree" >&2
  echo "       (needs include/ and nvvm/libdevice/libdevice.10.bc)" >&2
  exit 1
fi

if [ -z "$WRAPPER" ]; then
  for candidate in \
    "$(dirname "$($CLANG -print-resource-dir 2>/dev/null || true)")/include/__clang_cuda_runtime_wrapper.h" \
    "$($CLANG -print-resource-dir 2>/dev/null || true)/include/__clang_cuda_runtime_wrapper.h"; do
    if [ -f "$candidate" ]; then
      WRAPPER="$candidate"
      break
    fi
  done
fi

if [ -z "$WRAPPER" ] || [ ! -f "$WRAPPER" ]; then
  echo "error: could not locate __clang_cuda_runtime_wrapper.h; set CUDA_WRAPPER" >&2
  exit 1
fi

echo "Using $CLANG + $WRAPPER to generate LLVM IR"
TMP_LL=$(mktemp --suffix=.ll)
# The CUDA headers may need curand_mtgp32_kernel.h (unused by our kernels but
# included unconditionally by clang's CUDA runtime wrapper). Provide an empty
# stub in a temporary include directory if it is missing.
TMP_INC=$(mktemp -d)
trap 'rm -f "$TMP_LL"; rm -rf "$TMP_INC"' EXIT
if [ ! -f "$CUDA_PATH/include/curand_mtgp32_kernel.h" ]; then
  : > "$TMP_INC/curand_mtgp32_kernel.h"
fi

"$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 \
  -nocudainc -nocudalib \
  -Xclang -target-feature -Xclang +ptx70 \
  -I"$CUDA_PATH/include" -I"$TMP_INC" \
  -include "$WRAPPER" \
  -Wno-everything -O3 -S -emit-llvm "$SRC" -o "$TMP_LL"

"$LLC" -march=nvptx64 -mcpu=sm_80 -O3 "$TMP_LL" -o "$OUT"
echo "Wrote $OUT"
