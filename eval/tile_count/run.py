#!/usr/bin/env python3

import csv
import subprocess
import sys
from pathlib import Path

from common import CASES, bin_dir


def main():
  spruce_tile_count = bin_dir / "spruce-tile-count"

  with Path(__file__).with_name("out.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("op", "name", "tile_size", "einsum", "kind", "labels", "dimensions", "dense", "kept", "pruned", "pruned_pct"))
    output.flush()

    for op, name, einsum, *operands in CASES:
      for width in (4, 8, 16):
        args = [op, name, str(width), einsum, *operands]
        print(*args, flush=True)
        subprocess.run([spruce_tile_count, *args], stdout=output, check=True)


if __name__ == "__main__":
  main()
