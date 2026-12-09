"""Plot the percentage of dense work and tiles pruned by Spruce."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COUNT_COLUMNS = (
    "kind", "labels", "dimensions", "dense", "kept", "pruned", "pruned_pct"
)
SHORT_HEADER = ("case", *COUNT_COLUMNS)
FULL_HEADER = ("case", "tile_size", "einsum", *COUNT_COLUMNS)
OP_NAME_HEADER = ("op", "name", "tile_size", "einsum", *COUNT_COLUMNS)


def read_counts(source):
    reader = csv.reader(source)
    header = tuple(next(reader, ()))
    if header not in (OP_NAME_HEADER, FULL_HEADER, SHORT_HEADER):
        raise ValueError("expected a tile-count CSV header")

    rows = []
    for fields in reader:
        if not fields:
            continue
        if len(fields) == len(header):
            columns = header
        elif header == FULL_HEADER and len(fields) == len(SHORT_HEADER):
            # Some captures have the full header but omit case metadata.
            columns = SHORT_HEADER
        else:
            raise ValueError(f"line {reader.line_num}: unexpected CSV row width")
        row = dict(zip(columns, fields))
        if columns == OP_NAME_HEADER:
            row["case"] = f'{row["op"]}_{row["name"]}'
        try:
            dense, kept, pruned = (int(row[key]) for key in ("dense", "kept", "pruned"))
        except ValueError as error:
            raise ValueError(f"line {reader.line_num}: expected integer counts") from error
        if not 0 <= kept <= dense or pruned != dense - kept:
            raise ValueError(f"line {reader.line_num}: inconsistent tile counts")

        row["pruned_pct"] = 100 * pruned / dense if dense else float("nan")
        rows.append(row)
    if not rows:
        raise ValueError("no tile-count rows found")
    return rows


def plot_counts(rows, destination):
    runs = []
    for row in rows:
        if row["kind"] == "work":
            runs.append([row])
        elif runs and row["case"] == runs[-1][0]["case"]:
            runs[-1].append(row)
        else:
            raise ValueError("expected each benchmark run to start with a work row")

    input_count = max(sum(row["kind"] == "input" for row in run) for run in runs)
    headings = ["Work", *(f"Input {i + 1}" for i in range(input_count)), "Output"]
    cells = []
    run_labels = []
    run_counts = Counter()
    for run in sorted(runs, key=lambda run: run[0]["case"]):
        work = run[0]
        case = work["case"]
        run_counts[case] += 1
        width = work.get("tile_size")
        detail = f"tile {width}" if width else f"run {run_counts[case]}, tile size unknown"
        run_labels.append(f"{case}  ·  {detail}")

        inputs = [row for row in run if row["kind"] == "input"]
        output = next((row for row in run if row["kind"] == "output"), None)
        cells.append([work, *inputs, *([None] * (input_count - len(inputs))), output])

    values = [
        [row["pruned_pct"] if row else float("nan") for row in run]
        for run in cells
    ]
    figure, axes = plt.subplots(
        figsize=(max(8, 4 + 1.15 * len(headings)), 1.4 + 0.43 * len(runs)),
        layout="constrained",
    )
    palette = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    heatmap = axes.imshow(values, cmap=palette, vmin=0, vmax=100, aspect="auto")
    axes.set_title("Spruce tile pruning", loc="left", pad=16, fontweight="bold")
    axes.set_xticks(range(len(headings)), headings)
    axes.set_yticks(range(len(run_labels)), run_labels)
    axes.xaxis.tick_top()
    axes.tick_params(length=0, pad=7)
    for spine in axes.spines.values():
        spine.set_visible(False)
    for y, run in enumerate(cells):
        for x, row in enumerate(run):
            if row is None:
                continue
            rate = row["pruned_pct"]
            label = f"{rate:.2f}%" if int(row["dense"]) else "n/a"
            axes.text(x, y, label, ha="center", va="center", fontsize=9,
                      color="white" if rate >= 60 else "#172c43")
    figure.colorbar(heatmap, ax=axes, format=PercentFormatter(100),
                    label="Share of dense count pruned")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?",
                        default=Path(__file__).with_name("out.csv"))
    parser.add_argument(
        "-o", "--output", type=Path, help="chart path (default: CSV basename with .png)"
    )
    args = parser.parse_args()
    try:
        with args.csv.open(newline="", encoding="utf-8") as source:
            rows = read_counts(source)
        output = args.output or args.csv.with_suffix(".png")
        plot_counts(rows, output)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{args.csv}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
