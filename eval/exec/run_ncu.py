#!/usr/bin/env python3

import csv
import io
import shutil
import subprocess
import sys
from pathlib import Path

from common import CASES, bin_dir
from .run import backends


TENSOR_INSTRUCTIONS = "smsp__inst_executed_pipe_tensor.sum"


def read_launches(log):
    reader = csv.reader(log, skipinitialspace=True)
    columns = []
    units = {}
    case = None

    for row in reader:
        if not row:
            continue

        if row[0].startswith("# case "):
            case = row[0][len("# case "):]
            columns = []
        elif row[0] == "ID" and {"Process Name", "Kernel Name"}.issubset(row):
            columns = row
            units = {}
        elif columns and not row[0] and len(row) == len(columns):
            units = dict(zip(columns, row))
        elif columns and row[0].isdecimal():
            if len(row) != len(columns):
                raise ValueError(
                    f"line {reader.line_num}: expected {len(columns)} CSV "
                    f"fields, found {len(row)}"
                )
            launch = dict(zip(columns, row))
            launch["case"] = case
            yield launch, units


def metric(launch, column, suffix=""):
    value = launch.get(column, "").strip()
    if value.lower() in ("", "n/a", "nan", "-"):
        return "N/A"
    return f"{value}{suffix}"


def get_ncu():
  ncu = shutil.which("ncu")
  if ncu is None:
    sys.exit("ncu was not found on PATH")
  return ncu


def main():
  ncu = get_ncu()

  with Path(__file__).with_name("out_ncu.csv").open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("op", "case", "backend", "launch_id", "kernel", "tensor_core_instructions"))
    output.flush()

    for op, case, _, *operands in CASES:
      for backend in backends:
        executable = (bin_dir / f"{backend}-{op}").absolute()

        result = subprocess.run(
          [ncu, "--metrics", TENSOR_INSTRUCTIONS, "--page", "raw", "--csv",
          executable, "0", "1", *operands],
          stdout=subprocess.PIPE, text=True, check=True,
        )

        launches = list(read_launches(io.StringIO(result.stdout)))

        for launch, _ in launches:
          count = metric(launch, TENSOR_INSTRUCTIONS)
          if count == "N/A":
            count = ""
            print(f"{executable.name} ({case}), launch {launch['ID']}: "
                "Tensor Core counter unavailable", file=sys.stderr)
          writer.writerow((op, case, backend, launch["ID"], launch["Kernel Name"],
                   count.replace(",", "")))

        output.flush()


if __name__ == "__main__":
  main()
