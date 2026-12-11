#!/usr/bin/env python3

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from common import bin_dir


def positive_int(value):
  number = int(value)
  if number <= 0:
    raise argparse.ArgumentTypeError("expected a positive integer")
  return number


def write_matrix(path, size):
  per_row = size // 8
  with path.open("w", encoding="utf-8") as matrix:
    matrix.write("%%MatrixMarket matrix coordinate real general\n")
    matrix.write(f"{size} {size} {size * per_row}\n")
    for row in range(size):
      for offset in range(per_row):
        column = (row + offset) % size
        matrix.write(f"{row + 1} {column + 1} 1\n")


def emit_sample(writer, output, size, repetition, command):
  result = subprocess.run(
    command, stdout=subprocess.PIPE, text=True, check=True,
  )
  for line in result.stdout.splitlines():
    writer.writerow((size, repetition, *line.split(",")))
    output.flush()


def main():
  parser = argparse.ArgumentParser(description="Collect cold JIT benchmark timings")
  parser.add_argument("arch", type=positive_int, nargs="?", default=86)
  args = parser.parse_args()

  os.environ["CUDA_CACHE_DISABLE"] = "1"
  with Path(__file__).with_name("out.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("size", "repetition", "backend", "phase", "milliseconds"))
    output.flush()

    with TemporaryDirectory(prefix="spruce-jit-") as scratch:
      scratch_dir = Path(scratch)
      for size in (32, 64, 128, 256, 512, 1024, 2048):
        matrix = scratch_dir / f"a-{size}.mtx"
        write_matrix(matrix, size)

        spruce = [str(bin_dir / "spruce-jit"), str(matrix), str(size)]
        triton = [sys.executable, "-B", str(Path(__file__).with_name("triton_jit.py")),
                  "--arch", str(args.arch), str(size)]

        for repetition in range(1, 21):
          commands = (spruce, triton) if repetition % 2 else (triton, spruce)
          for command in commands:
            emit_sample(writer, output, size, repetition, command)


if __name__ == "__main__":
  main()
