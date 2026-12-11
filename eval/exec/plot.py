"""Plot median GPU execution times by tensor operands for each operation."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CASES


BACKEND_STYLES = {
    "spruce": ("Spruce", "#0072b2", "o", "-"),
    "cusparse": ("cuSPARSE", "#d55e00", "s", "--"),
    "taco": ("TACO", "#009e73", "^", "-."),
    "nacho": ("Nacho", "#555555", "D", ":"),
}
OPERATION_TITLES = {"spmm": "SpMM", "spgemm": "SpGEMM", "mttkrp": "MTTKRP"}


def read_samples(source):
    reader = csv.DictReader(source)
    columns = set(reader.fieldnames or ())
    if not {"op", "backend", "phase", "ms"} <= columns or not {"name", "case"} & columns:
        raise ValueError("expected op,name,backend,phase,ms columns (case is also accepted)")
    name_column = "name" if "name" in columns else "case"

    samples = defaultdict(lambda: defaultdict(list))
    for row in reader:
        op = row["op"]
        if op not in OPERATION_TITLES or row["phase"] != "gpu-operation":
            continue

        case, backend = row[name_column], row["backend"]
        if not case or backend not in BACKEND_STYLES:
            raise ValueError(f"line {reader.line_num}: invalid {op} case or backend")

        try:
            elapsed = float(row["ms"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {reader.line_num}: invalid execution time") from error

        samples[op][case, backend].append(elapsed)
    if not samples:
        raise ValueError("no GPU execution samples found")
    return samples


def format_operands(op, inputs):
    if op == "spmm":
        matrix, width = inputs
        return f"{matrix.name}\nDense RHS (N={width})"
    return "\n".join(path.name for path in inputs)


def plot_operation(op, samples, output):
    recorded_cases = dict.fromkeys(case for case, _ in samples)
    operands = {
        name: format_operands(op, inputs)
        for operation, name, _, *inputs in CASES
        if operation == op and name in recorded_cases
    }
    for case in recorded_cases:
        operands.setdefault(case, case)

    figure, axes = plt.subplots(figsize=(max(6, 1.75 * len(operands)), 4), layout="constrained")
    positions = list(range(len(operands)))
    for backend, (label, color, marker, linestyle) in BACKEND_STYLES.items():
        if not any((case, backend) in samples for case in operands):
            continue
        times = [
            median(samples[case, backend]) if (case, backend) in samples else math.nan
            for case in operands
        ]
        axes.plot(positions, times, color=color, marker=marker, linestyle=linestyle, label=label)
    axes.set_xticks(positions, list(operands.values()))
    axes.set_xlabel("Tensor operands")
    axes.set_ylabel("Median GPU execution time (ms)")
    axes.set_title(f"{OPERATION_TITLES[op]} execution")
    axes.set_ylim(bottom=0)
    axes.grid(axis="y", alpha=0.25)
    axes.set_axisbelow(True)
    axes.legend()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    directory = Path(__file__).parent
    with (directory / "out.csv").open(newline="", encoding="utf-8") as source:
        samples = read_samples(source)

    for op in OPERATION_TITLES:
        if op in samples:
            output = directory / f"{op}.png"
            plot_operation(op, samples[op], output)
            print(output)


if __name__ == "__main__":
    main()
