#!/usr/bin/env bash

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 1
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../build/bin"}
warmup=${1:-5}
iterations=${2:-30}
a="$eval_dir/data/a.mtx"
b="$eval_dir/data/b.mtx"
width=16
mttkrp="$eval_dir/../test/data/mttkrp"

"$bin_dir/spruce-spgemm" "$warmup" "$iterations" "$a" "$b"
"$bin_dir/cusparse-spgemm" "$warmup" "$iterations" "$a" "$b"
"$bin_dir/taco-spgemm" "$warmup" "$iterations" "$a" "$b"
"$bin_dir/nacho-spgemm" "$warmup" "$iterations" "$a" "$b"

"$bin_dir/spruce-spmm" "$warmup" "$iterations" "$a" "$width"
"$bin_dir/cusparse-spmm" "$warmup" "$iterations" "$a" "$width"
"$bin_dir/taco-spmm" "$warmup" "$iterations" "$a" "$width"
"$bin_dir/nacho-spmm" "$warmup" "$iterations" "$a" "$width"

"$bin_dir/spruce-mttkrp" "$warmup" "$iterations" "$mttkrp/x.tns" "$mttkrp/b.mtx" "$mttkrp/c.mtx"
