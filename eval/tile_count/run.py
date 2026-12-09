#!/usr/bin/env python3

import csv
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

from cases import CASES


def main():
  directory = Path(__file__).resolve().parent
  executable = EVAL_DIR.parent / "build/bin/spruce-tile-count"

  with (directory / "out.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow((
      "op", "name", "tile_size", "einsum", "kind", "labels", "dimensions",
      "dense", "kept", "pruned", "pruned_pct",
    ))
    output.flush()

    for op, name, einsum, *operands in CASES:
      for width in (4, 8, 16):
        args = [op, name, str(width), einsum, *operands]
        print(*args, flush=True)
        subprocess.run([executable, *args], stdout=output, check=True)


if __name__ == "__main__":
  main()
