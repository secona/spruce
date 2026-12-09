#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin_dir=${SPRUCE_BIN_DIR:-"$eval_dir/../../build/bin"}
spruce_tile_count="$bin_dir/spruce-tile-count"
data="$eval_dir/../data"
mttkrp="$eval_dir/../../test/data/mttkrp"

printf 'case,tile_size,einsum,kind,labels,dimensions,dense,kept,pruned,pruned_pct\n'
for width in 4 8 16; do
  ${spruce_tile_count} spmm_clustered "$width" 'ij,jk->ik' "$data/spmm_clustered.mtx" 32
  ${spruce_tile_count} spmm_spread "$width" 'ij,jk->ik' "$data/spmm_spread.mtx" 32
  ${spruce_tile_count} spgemm "$width" 'ij,jk->ik' "$data/a.mtx" "$data/b.mtx"
  for matrix in G1 G11 GD00_a; do
    file="$data/$matrix-real.mtx"
    ${spruce_tile_count} "spgemm_$matrix" "$width" 'ij,jk->ik' "$file" "$file"
  done
  ${spruce_tile_count} mttkrp "$width" 'ijk,jr,kr->ir' "$mttkrp/x.tns" "$mttkrp/b.mtx" "$mttkrp/c.mtx"
done
