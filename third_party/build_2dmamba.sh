#!/bin/bash
# Build 2DMamba's 2-D selective scan kernel (cuda_kernel -> v2dmamba_scan/pscan.so) for the current GPU and PyTorch.
# Applies patches/2DMamba.patch first: CUB 2 names removed in CUDA 13 (include/cub_compat.cuh, pre-included), the
# C++11 ABI of current PyTorch wheels, and atomic accumulation of dB / dC in the backward kernel (the released kernel
# adds them with a plain +=, so thread blocks of different channels that share B and C overwrite each other).
#   bash third_party/build_2dmamba.sh          (after fetch_baselines.sh; checked by explore3d/check_v2dmamba.py)
set -e
cd "$(dirname "$0")/baselines/2DMamba"
git apply --check ../../patches/2DMamba.patch 2>/dev/null && git apply ../../patches/2DMamba.patch
cd cuda_kernel
ARCH=$(python -c "import torch; print(''.join(map(str, torch.cuda.get_device_capability())))")
PYROOT=$(python -c "import sys; print(sys.prefix)")
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDACXX=$CUDA_HOME/bin/nvcc
rm -rf build
cmake -DCMAKE_BUILD_TYPE=Release -DPython_ROOT_DIR="$PYROOT" -DCUDA_ARCHS="$ARCH" -DOUTPUT_DIRECTORY=../../v2dmamba_scan \
      -DCMAKE_CUDA_FLAGS="-include $PWD/include/cub_compat.cuh" -B build
cmake --build build -- -j32
