#!/usr/bin/env python3
"""Count Tensor Core instructions for the shared evaluation cases."""

import csv
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

from cases import CASES
from parse_ncu import TENSOR_INSTRUCTIONS, metric, read_launches


BACKENDS = ("spruce", "cusparse", "nacho")


def main():
    ncu = shutil.which("ncu")
    if ncu is None:
        sys.exit("ncu was not found on PATH")

    bin_dir = Path(os.environ.get("SPRUCE_BIN_DIR") or EVAL_DIR.parent / "build/bin").absolute()

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("op", "case", "backend", "launch_id", "kernel", "tensor_core_instructions"))

    sys.stdout.flush()
    failed = False
    for op, case, _, *operands in CASES:
        for backend in BACKENDS:
            binary = bin_dir / f"{backend}-{op}"
            try:
                result = subprocess.run(
                    [ncu, "--metrics", TENSOR_INSTRUCTIONS, "--page", "raw", "--csv",
                     binary, "0", "1", *operands],
                    stdout=subprocess.PIPE, text=True, check=True,
                )
                launches = list(read_launches(io.StringIO(result.stdout)))
                if not launches:
                    print(result.stdout, end="", file=sys.stderr)
                    raise ValueError("no profiled kernel launches")
            except (OSError, subprocess.CalledProcessError, ValueError, csv.Error) as error:
                failed = True
                if isinstance(error, subprocess.CalledProcessError) and error.stdout:
                    print(error.stdout, end="", file=sys.stderr)
                print(f"{binary.name} ({case}): {error}", file=sys.stderr)
                continue

            for launch, _ in launches:
                count = metric(launch, TENSOR_INSTRUCTIONS)
                if count == "N/A":
                    failed = True
                    count = ""
                    print(f"{binary.name} ({case}), launch {launch['ID']}: "
                          "Tensor Core counter unavailable", file=sys.stderr)
                writer.writerow((op, case, backend, launch["ID"], launch["Kernel Name"],
                                 count.replace(",", "")))
            sys.stdout.flush()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
