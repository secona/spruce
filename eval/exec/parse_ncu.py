"""Print kernel launch metrics from an Nsight Compute raw CSV log."""

import argparse
import csv
from pathlib import Path


DURATION = "gpu__time_duration.sum"
TENSOR_INSTRUCTIONS = "smsp__inst_executed_pipe_tensor.sum"
REGISTERS_PER_THREAD = "launch__registers_per_thread"
STATIC_SHARED_MEMORY = "launch__shared_mem_per_block_static"
DYNAMIC_SHARED_MEMORY = "launch__shared_mem_per_block_dynamic"
THEORETICAL_OCCUPANCY = "sm__maximum_warps_per_active_cycle_pct"

BACKEND_NAMES = {
    "spruce": "Spruce",
    "cusparse": "cuSPARSE",
    "nacho": "Nacho",
    "taco": "TACO",
}

MICROSECONDS_PER_UNIT = {
    "ns": 0.001,
    "us": 1,
    "µs": 1,
    "μs": 1,
    "ms": 1000,
    "s": 1000000,
}


def read_launches(log):
    """Yield each launch's columns and the units from its CSV table."""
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
            # The units row has an empty launch ID.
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


def format_duration(launch, units):
    value = metric(launch, DURATION)
    if value == "N/A":
        return value

    # Nsight Compute CSV uses base units by default.
    unit = units.get(DURATION) or "ns"
    scale = MICROSECONDS_PER_UNIT.get(unit)
    if scale is None:
        return f"{value} {unit}"
    microseconds = float(value.replace(",", "")) * scale
    return f"{microseconds:.3f} µs"


def print_report(launches):
    previous_process = None
    previous_case = None
    for launch, units in launches:
        process = launch["Process Name"]
        case = launch.get("case")
        if case != previous_case:
            if previous_case is not None:
                print()
            print(case)
            previous_case = case
            previous_process = None
        if process != previous_process:
            if previous_process is not None:
                print()
            backend = process.rsplit("-", 1)[0]
            print(BACKEND_NAMES.get(backend, process))
            previous_process = process

        block = metric(launch, "Block Size")
        grid = metric(launch, "Grid Size")
        registers = metric(launch, REGISTERS_PER_THREAD)
        static_shared = metric(launch, STATIC_SHARED_MEMORY, " B")
        dynamic_shared = metric(launch, DYNAMIC_SHARED_MEMORY, " B")
        occupancy = metric(launch, THEORETICAL_OCCUPANCY, "%")

        print(f"  [{launch['ID']}] {launch['Kernel Name']}")
        if DURATION in launch:
            print(f"      GPU duration: {format_duration(launch, units)}")
        if TENSOR_INSTRUCTIONS in launch:
            print(f"      Tensor Core instructions: {metric(launch, TENSOR_INSTRUCTIONS)}")
        print(f"      Block: {block}  Grid: {grid}")
        print(
            f"      Registers/thread: {registers}  Shared memory: "
            f"{static_shared} static, {dynamic_shared} dynamic"
        )
        print(f"      Theoretical occupancy: {occupancy}")

    if previous_process is None:
        raise ValueError("no Nsight Compute kernel launches found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="raw Nsight Compute CSV output")
    args = parser.parse_args()

    try:
        with args.log.open(encoding="utf-8-sig", newline="") as log:
            print_report(read_launches(log))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {args.log}: {error}\n")


if __name__ == "__main__":
    main()
