#!/usr/bin/env python3

import csv
import subprocess
import sys
from pathlib import Path

from common import CASES, bin_dir


backends = ("spruce", "cusparse", "taco", "nacho")

def main():
  warmup = (sys.argv[1] if len(sys.argv) > 1 else "") or "5"
  iterations = (sys.argv[2] if len(sys.argv) > 2 else "") or "30"

  with Path(__file__).with_name("out.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("op", "name", "backend", "phase", "ms"))
    output.flush()

    for op, name, _, *inputs in CASES:
      for backend in backends:
        executable = (bin_dir / f"{backend}-{op}").absolute()
        print(f"CHECK {backend}: {op}/{name}", flush=True)

        result = subprocess.run(
          [executable, warmup, iterations, *inputs],
          stdout=subprocess.PIPE, text=True, check=True,
        )

        for line in result.stdout.splitlines():
          fields = line.split(",")
          writer.writerow((op, name, *fields[1:]))

        output.flush()


if __name__ == "__main__":
  main()
