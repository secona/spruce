#!/usr/bin/env python3
"""Run the correctness checks for the evaluation cases."""

import os
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

from cases import CASES


def main():
    bin_dir = Path(os.environ.get("SPRUCE_BIN_DIR") or EVAL_DIR.parent / "build/bin")
    failed = False
    for op, case, _, *operands in CASES:
        binary = (bin_dir / f"check-{op}").absolute()
        print(f"{op}/{case}", flush=True)
        try:
            subprocess.run([binary, *operands], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"{binary.name} ({case}): {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
