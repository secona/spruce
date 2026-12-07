#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../build/bin"}

usage() {
  printf 'usage: %s [--output PATH] [A.mtx B.mtx]\n' "$0"
}

output=ncu.log
if [[ ${1:-} == --output ]]; then
  if (( $# < 2 )) || [[ -z $2 ]]; then
    usage >&2
    exit 2
  fi
  output=$2
  shift 2
fi

if (( $# == 0 )); then
  set -- "$eval_dir/data/G11-real.mtx" "$eval_dir/data/G11-real.mtx"
elif (( $# != 2 )); then
  usage >&2
  exit 2
fi

if [[ $output -ef $1 || $output -ef $2 ]]; then
  printf 'Output file is also an input matrix: %s\n' "$output" >&2
  exit 2
fi

metrics=(--metrics gpu__time_duration.sum --page raw --csv)
sample=(--warmup 0 --iterations 1)

printf 'Writing Nsight Compute output to %s\n' "$output" >&2
{
  ncu "${metrics[@]}" "$bin_dir/spruce-spgemm" "${sample[@]}" -- "$@"
  ncu "${metrics[@]}" "$bin_dir/cusparse-spgemm" "${sample[@]}" -- "$@"
  ncu "${metrics[@]}" "$bin_dir/nacho-spgemm" "${sample[@]}" -- "$@"
} > "$output" 2>&1
