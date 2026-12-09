#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../build/bin"}
data="$eval_dir/data"
mttkrp="$eval_dir/../test/data/mttkrp"

run_case() {
  local name=$1
  shift
  "$bin_dir/spruce-tile-count" "$@" |
    awk -v prefix="$name,$1,\"$2\"," 'NR > 1 { print prefix $0 }'
}

printf 'case,tile_size,einsum,kind,labels,dense,kept,pruned,pruned_pct\n'
for width in 4 8 16; do
  run_case spmm_clustered "$width" 'ij,jk->ik' "$data/spmm_clustered.mtx" 32
  run_case spmm_spread "$width" 'ij,jk->ik' "$data/spmm_spread.mtx" 32
  run_case spgemm "$width" 'ij,jk->ik' "$data/a.mtx" "$data/b.mtx"
  for matrix in G1 G11 GD00_a; do
    file="$data/$matrix-real.mtx"
    run_case "spgemm_$matrix" "$width" 'ij,jk->ik' "$file" "$file"
  done
  run_case mttkrp "$width" 'ijk,jr,kr->ir' "$mttkrp/x.tns" "$mttkrp/b.mtx" "$mttkrp/c.mtx"
done
