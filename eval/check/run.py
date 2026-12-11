#!/usr/bin/env python3

import csv
import subprocess
import sys
from pathlib import Path

from common import CASES, bin_dir


def mismatch_values(stderr):
  for line in stderr.splitlines():
    if not line.startswith("CHECK_MISMATCH\t"):
      continue
    fields = line.split("\t")
    if len(fields) != 5:
      raise ValueError(f"invalid CHECK_MISMATCH record: {line!r}")
    return fields[1:]
  return ("", "", "", "")


def main():
  with Path(__file__).with_name("out.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("op", "name", "result", "row", "col", "actual", "expected"))
    output.flush()

    for op, name, _, *operands in CASES:
      binary = (bin_dir / f"check-{op}").absolute()
      print(f"CHECK {op}/{name}", flush=True)

      try:
        completed = subprocess.run(
          [binary, *operands], check=True, capture_output=True, text=True,
        )
        print(completed.stdout, end="", flush=True)
        writer.writerow((op, name, "YES", "", "", "", ""))
      except subprocess.CalledProcessError as error:
        # 80 is our custom return code to say that the assert correctness failed
        print(error.stdout or "", end="", flush=True)
        print(error.stderr or "", end="", file=sys.stderr, flush=True)
        row, col, actual, expected = mismatch_values(error.stderr or "")
        result = "NO" if error.returncode == 80 else "ERR"
        writer.writerow((op, name, result, row, col, actual, expected))
      except OSError as error:
        writer.writerow((op, name, "ERR", "", "", "", ""))
      output.flush()


if __name__ == "__main__":
  main()
