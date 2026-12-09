#!/usr/bin/env bash
set -euo pipefail

spruce_tile_count="../../build/bin/spruce-tile-count"
data="../data"
mttkrp="$data/mttkrp"
out="out.csv"

run() {
  echo "$@"
  ${spruce_tile_count} "$@" >> $out
}

echo 'case,tile_size,einsum,kind,labels,dimensions,dense,kept,pruned,pruned_pct\n' > $out

for width in 4 8 16; do
  run spmm_clustered "$width" 'ij,jk->ik' "$data/spmm_clustered.mtx" 32
  run spmm_spread "$width" 'ij,jk->ik' "$data/spmm_spread.mtx" 32
  run spgemm "$width" 'ij,jk->ik' "$data/a.mtx" "$data/b.mtx"
  for matrix in G1 G11 GD00_a; do
    file="$data/$matrix-real.mtx"
    run "spgemm_$matrix" "$width" 'ij,jk->ik' "$file" "$file"
  done
  run mttkrp "$width" 'ijk,jr,kr->ir' "$mttkrp/x.tns" "$mttkrp/b.mtx" "$mttkrp/c.mtx"
done
