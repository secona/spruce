#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../build/bin"}

usage() {
  printf 'usage: %s [--output PATH] [WARMUP ITERATIONS [A.mtx B.mtx]]\n' "$0"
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

case $# in
  0)
    warmup=0
    iterations=1
    a_path="$eval_dir/data/G11-real.mtx"
    b_path="$eval_dir/data/G11-real.mtx"
    ;;
  2)
    warmup=$1
    iterations=$2
    a_path="$eval_dir/data/G11-real.mtx"
    b_path="$eval_dir/data/G11-real.mtx"
    ;;
  4)
    warmup=$1
    iterations=$2
    a_path=$3
    b_path=$4
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if [[ $output -ef $a_path || $output -ef $b_path ]]; then
  printf 'Output file is also an input matrix: %s\n' "$output" >&2
  exit 2
fi

metrics=(--metrics gpu__time_duration.sum --page raw --csv)
sample=("$warmup" "$iterations")

printf 'Writing Nsight Compute output to %s\n' "$output" >&2
{
  ncu "${metrics[@]}" "$bin_dir/spruce-spgemm" "${sample[@]}" "$a_path" "$b_path"
  ncu "${metrics[@]}" "$bin_dir/cusparse-spgemm" "${sample[@]}" "$a_path" "$b_path"
  ncu "${metrics[@]}" "$bin_dir/nacho-spgemm" "${sample[@]}" "$a_path" "$b_path"
} > "$output" 2>&1
