#!/usr/bin/env bash

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/data" || exit 1

# Some of the matrices need modifications in the header because TACO's reader
# only accepts matrices with real values.

# -- G11.mtx -------------------------------------------------------------------
wget -nc https://suitesparse-collection-website.herokuapp.com/MM/Gset/G11.tar.gz
tar xzf G11.tar.gz
mv G11/G11.mtx .
rm -rf G11 G11.tar.gz
sed '1s/ coordinate integer / coordinate real /' G11.mtx > G11-real.mtx

# -- G1.mtx --------------------------------------------------------------------
wget -nc https://suitesparse-collection-website.herokuapp.com/MM/Gset/G1.tar.gz
tar xzf G1.tar.gz
mv G1/G1.mtx .
rm -rf G1 G1.tar.gz
awk '
  NR == 1 { sub(/ coordinate pattern /, " coordinate real "); print; next }
  /^%/ || NF == 0 { print; next }
  !dimensions { dimensions = 1; print; next }
  { print $1, $2, 1 }
' G1.mtx > G1-real.mtx

# -- GD00_a.mtx ----------------------------------------------------------------
wget -nc https://suitesparse-collection-website.herokuapp.com/MM/Pajek/GD00_a.tar.gz
tar xzf GD00_a.tar.gz
mv GD00_a/GD00_a.mtx .
rm -rf GD00_a GD00_a.tar.gz
awk '
  NR == 1 { sub(/ coordinate pattern /, " coordinate real "); print; next }
  /^%/ || NF == 0 { print; next }
  !dimensions { dimensions = 1; print; next }
  { print $1, $2, 1 }
' GD00_a.mtx > GD00_a-real.mtx
