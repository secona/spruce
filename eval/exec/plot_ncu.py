import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm


COUNT_COLUMN = "tensor_core_instructions"
BACKEND_LABELS = {"cusparse": "cuSPARSE", "taco": "TACO"}


def read_totals(source):
    reader = csv.DictReader(source)
    required = {"op", "case", "backend", COUNT_COLUMN}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("expected op,case,backend,tensor_core_instructions columns")

    totals = defaultdict(dict)
    for row in reader:
        op, case, backend = (row[name] for name in ("op", "case", "backend"))
        raw = row[COUNT_COLUMN]
        if not (op and case and backend) or raw is None or None in row:
            raise ValueError(f"line {reader.line_num}: invalid launch row")

        key = case, backend
        if raw.strip().lower() in ("", "n/a", "nan", "-"):
            # A missing launch count makes the total for this run unknown.
            totals[op][key] = None
            continue

        try:
            count = Decimal(raw)
            if not count.is_finite() or count < 0 or count != count.to_integral_value():
                raise ValueError
        except (InvalidOperation, ValueError) as error:
            raise ValueError(f"line {reader.line_num}: invalid instruction count {raw!r}") from error

        previous = totals[op].get(key, 0)
        if previous is not None:
            totals[op][key] = previous + int(count)

    if not totals:
        raise ValueError("no kernel launches found")
    return totals


def plot_operation(op, totals, destination):
    cases = list(dict.fromkeys(case for case, _ in totals))
    backends = list(dict.fromkeys(backend for _, backend in totals))
    counts = [[totals.get((case, backend)) for backend in backends] for case in cases]
    values = [[float("nan") if count is None else count for count in row] for row in counts]
    maximum = max((count for count in totals.values() if count is not None), default=0)

    figure, axes = plt.subplots(
        figsize=(max(6, 2.5 + 1.35 * len(backends)), 1.5 + 0.42 * len(cases)),
        layout="constrained",
    )
    # Keep zero visible and give small nonzero counts room alongside large runs.
    norm = SymLogNorm(linthresh=1, vmin=0, vmax=max(1, maximum))
    palette = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    heatmap = axes.imshow(values, cmap=palette, norm=norm, aspect="auto")
    axes.set_title(f"{op.upper()} Tensor Core instructions", loc="left", pad=16)
    axes.set_xticks(range(len(backends)), [BACKEND_LABELS.get(b, b.title()) for b in backends])
    axes.set_yticks(range(len(cases)), cases)
    axes.xaxis.tick_top()
    axes.tick_params(length=0, pad=7)

    for y, row in enumerate(counts):
        for x, count in enumerate(row):
            label = "N/A" if count is None else f"{count:,}"
            color = "white" if count is not None and norm(count) > 0.65 else "#172c43"
            axes.text(x, y, label, ha="center", va="center", color=color, fontsize=9)

    if maximum:
        figure.colorbar(heatmap, ax=axes, label="Total instructions across launches")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main():
    directory = Path(__file__).parent
    with (directory / "out_ncu.csv").open(newline="", encoding="utf-8") as source:
        totals = read_totals(source)

    for op, counts in totals.items():
        destination = directory / f"ncu_{op}.png"
        plot_operation(op, counts, destination)
        print(destination)


if __name__ == "__main__":
    main()
