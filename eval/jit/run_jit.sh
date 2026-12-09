#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../../build/bin"}
arch=${1:-86}

export CUDA_CACHE_DISABLE=1

"$bin_dir/spruce-jit" "$eval_dir/../data/spmm_clustered.mtx" 32

python -B "$eval_dir/triton_spmm.py" --jit --load --arch "$arch"
