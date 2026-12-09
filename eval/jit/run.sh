#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../../build/bin"}
arch=${1:-86}

export CUDA_CACHE_DISABLE=1

emit_sample() {
  local size=$1 repetition=$2
  shift 2
  "$@" | while IFS= read -r row; do
    printf '%s,%s,%s\n' "$size" "$repetition" "$row"
  done
}

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

printf 'size,repetition,backend,phase,milliseconds\n'
for size in 32 64 128 256 512 1024 2048; do
  matrix="$scratch/a-$size.mtx"
  awk -v size="$size" 'BEGIN {
    per_row = size / 8
    print "%%MatrixMarket matrix coordinate real general"
    print size, size, size * per_row
    for (row = 0; row < size; ++row)
      for (offset = 0; offset < per_row; ++offset)
        print row + 1, (row + offset) % size + 1, 1
  }' > "$matrix"

  spruce=("$bin_dir/spruce-jit" "$matrix" "$size")
  triton=(python -B "$eval_dir/triton_jit.py" --arch "$arch" "$size")
  for ((repetition = 1; repetition <= 20; ++repetition)); do
    if ((repetition % 2)); then
      emit_sample "$size" "$repetition" "${spruce[@]}"
      emit_sample "$size" "$repetition" "${triton[@]}"
    else
      emit_sample "$size" "$repetition" "${triton[@]}"
      emit_sample "$size" "$repetition" "${spruce[@]}"
    fi
  done
done
