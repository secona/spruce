#!/usr/bin/env python3

import csv
import subprocess
import sys
from pathlib import Path

from common import CASES, bin_dir


def main():
  with Path(__file__).with_name("out.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("op", "name", "result"))
    output.flush()

    for op, name, _, *operands in CASES:
      binary = (bin_dir / f"check-{op}").absolute()
      print(f"CHECK {op}/{name}", flush=True)

      try:
        subprocess.run([binary, *operands], check=True)
        writer.writerow((op, name, "YES"))
      except subprocess.CalledProcessError as error:
        # 80 is our custom return code to say that the assert correctness failed
        writer.writerow((op, name, "NO" if error.returncode == 80 else "ERR"))
      except OSError as error:
        writer.writerow((op, name, "ERR"))


if __name__ == "__main__":
  main()
