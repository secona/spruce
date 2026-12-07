#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../build/bin"}

if (( $# == 0 )); then
  set -- "$eval_dir/data/G11-real.mtx" "$eval_dir/data/G11-real.mtx"
elif (( $# != 2 )); then
  printf 'usage: %s [A.mtx B.mtx]\n' "$0" >&2
  exit 2
fi

metrics=(--metrics gpu__time_duration.sum --page raw --csv)
sample=(--warmup 0 --iterations 1)

ncu "${metrics[@]}" "$bin_dir/spruce-spgemm" "${sample[@]}" -- "$@"
ncu "${metrics[@]}" "$bin_dir/cusparse-spgemm" "${sample[@]}" -- "$@"
ncu "${metrics[@]}" "$bin_dir/nacho-spgemm" "${sample[@]}" -- "$@"
