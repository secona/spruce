#!/usr/bin/env python3

import os
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

from cases import CASES


def main():
  bin_dir = Path(os.environ.get("SPRUCE_BIN_DIR") or EVAL_DIR.parent / "build/bin")
  warmup = (sys.argv[1] if len(sys.argv) > 1 else "") or "5"
  iterations = (sys.argv[2] if len(sys.argv) > 2 else "") or "30"

  backends = ("spruce", "cusparse", "taco", "nacho")
  operation_backends = {
    "spmm": backends,
    "spgemm": backends,
    "mttkrp": backends,
  }

  failed = False
  for op, case, _, *inputs in CASES:
    for backend in operation_backends[op]:
      executable = (bin_dir / f"{backend}-{op}").absolute()
      try:
        subprocess.run([executable, warmup, iterations, *inputs], check=True)
      except (OSError, subprocess.CalledProcessError) as error:
        print(f"{backend}-{op} ({case}): {error}", file=sys.stderr)
        failed = True
  return int(failed)


if __name__ == "__main__":
  sys.exit(main())
