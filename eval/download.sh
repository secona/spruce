#!/usr/bin/env bash
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$eval_dir/data"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

download_matrix() {
  local group=$1 matrix=$2
  if [[ -s "$matrix.mtx" ]]; then
    return
  fi
  curl -fsSL --retry 2 \
    "https://suitesparse-collection-website.herokuapp.com/MM/$group/$matrix.tar.gz" \
    -o "$scratch/$matrix.tar.gz"
  tar -xOzf "$scratch/$matrix.tar.gz" "$matrix/$matrix.mtx" > "$scratch/$matrix.mtx"
  mv -- "$scratch/$matrix.mtx" "$matrix.mtx"
}

as_real() {
  awk '
    NR == 1 {
      pattern = ($4 == "pattern")
      sub(/ coordinate (integer|pattern) /, " coordinate real ")
      print
      next
    }
    /^%/ || NF == 0 { print; next }
    !dimensions { dimensions = 1; print; next }
    pattern { print $1, $2, 1; next }
    { print }
  ' "$1"
}

transpose() {
  awk '
    /^%/ || NF == 0 { print; next }
    { print $2, $1, $3 }
  ' "$1"
}

scale_to_unit_max() {
  awk '
    /^%/ || NF == 0 { next }
    !dimensions { dimensions = 1; next }
    {
      magnitude = $3 < 0 ? -$3 : $3
      if (magnitude > max) max = magnitude
    }
    END { print max ? sprintf("%.17g", max) : 1 }
  ' "$1" > "$scratch/scale"
  awk -v scale="$(cat "$scratch/scale")" '
    /^%/ || NF == 0 { print; next }
    !dimensions { dimensions = 1; print; next }
    { printf "%s %s %.17g\n", $1, $2, $3 / scale }
  ' "$1"
}

download_matrix Gset G11
download_matrix Gset G1
download_matrix Pajek GD00_a
# TACO expects real values in these Matrix Market fixtures.
for matrix in G11 G1 GD00_a; do
  as_real "$matrix.mtx" > "$scratch/$matrix-real.mtx"
  mv -- "$scratch/$matrix-real.mtx" "$matrix-real.mtx"
done

download_matrix HB illc1850
download_matrix LPnetlib lp_scsd6
download_matrix Bai dw1024
download_matrix HB bcsstk13

for matrix in illc1850 lp_scsd6; do
  transpose "$matrix.mtx" > "$scratch/$matrix-transpose.mtx"
  mv -- "$scratch/$matrix-transpose.mtx" "$matrix-transpose.mtx"
done

scale_to_unit_max bcsstk13.mtx > "$scratch/bcsstk13-scaled.mtx"
mv -- "$scratch/bcsstk13-scaled.mtx" bcsstk13-scaled.mtx

python3 -B "$eval_dir/generate_mttkrp.py"
