"""Plot cold SpMM preparation and JIT timings from run.py."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, PercentFormatter, StrMethodFormatter


PHASES = {
    "spruce": ("spa", "pack", "codegen-device", "jit-load"),
    "triton": ("triton-total",),
}

PHASE_LABELS = {
    "spa": "Sparsity analysis",
    "pack": "Packing",
    "codegen-device": "Tile IR generation",
    "jit-load": "Driver compile and load",
    "triton-compile": "Triton compile",
    "triton-load-binary": "Cubin load",
}

BREAKDOWN_PHASES = {
    "spruce": PHASES["spruce"],
    "triton": ("triton-compile", "triton-load-binary"),
}


def read_samples(source):
    reader = csv.DictReader(source)
    required = {"repetition", "backend", "phase", "milliseconds"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("expected repetition, backend, phase, and milliseconds columns")

    has_size = "size" in reader.fieldnames
    repetitions = {}
    for row in reader:
        try:
            repetition = int(row["repetition"])
            size = int(row["size"]) if has_size else 0
            if repetition < 1 or (has_size and size < 1):
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {reader.line_num}: invalid size or repetition") from error

        timings = repetitions.setdefault((size, repetition), {})
        backend, phase = row["backend"], row["phase"]
        if phase not in (*PHASES.get(backend, ()), *BREAKDOWN_PHASES.get(backend, ())):
            continue
        key = (backend, phase)
        if key in timings:
            raise ValueError(f"line {reader.line_num}: duplicate {backend} {phase}")
        try:
            time = float(row["milliseconds"])
            if not math.isfinite(time) or time < 0:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {reader.line_num}: invalid timing") from error
        timings[key] = time

    if not repetitions:
        raise ValueError("no repetitions found")
    samples = {}
    phase_samples = {}
    for (size, repetition), timings in sorted(repetitions.items()):
        group = samples.setdefault(size, {backend: [] for backend in PHASES})
        phases_at_size = phase_samples.setdefault(size, {})
        location = f"size {size}, repetition {repetition}" if size else f"repetition {repetition}"
        for backend, phases in PHASES.items():
            try:
                total = sum(timings[backend, phase] for phase in phases)
            except KeyError as error:
                _, phase = error.args[0]
                raise ValueError(f"{location}: missing {backend} {phase}") from error
            if not math.isfinite(total) or total <= 0:
                raise ValueError(f"{location}: invalid {backend} total for a log scale")
            group[backend].append(total)
            for phase in BREAKDOWN_PHASES[backend]:
                key = (backend, phase)
                if key not in timings:
                    raise ValueError(f"{location}: missing {backend} {phase}")
                phases_at_size.setdefault(key, []).append(timings[key])
    return samples, phase_samples


def plot_line_graph(samples, output):
    figure, axes = plt.subplots(figsize=(max(6, 1.5 * len(samples)), 4), layout="constrained")
    sizes = list(samples)
    for backend, color, marker, linestyle in (
        ("spruce", "#0072b2", "o", "-"),
        ("triton", "#b63232", "s", "--"),
    ):
        axes.plot(
            sizes,
            [median(group[backend]) for group in samples.values()],
            marker=marker,
            linestyle=linestyle,
            color=color,
            label=backend.capitalize(),
        )
    if 0 in samples:
        axes.set_xticks([0], [f"n={len(samples[0]['spruce'])}"])
    else:
        axes.set_xscale("log", base=2)
        axes.set_xlabel("Matrix size (rows × columns, log₂ scale)")
        axes.set_xticks(sizes, [f"{size}×{size}" for size in sizes])
    axes.legend()
    axes.set_ylabel("Median preparation and JIT time (ms, log scale)")
    axes.set_title("Cold SpMM JIT")
    axes.set_yscale("log")
    axes.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.25, 2, 3, 4, 5, 6, 8)))
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axes.minorticks_off()
    axes.margins(y=0.12)
    axes.grid(axis="y", alpha=0.25)
    axes.set_axisbelow(True)
    figure.savefig(output, dpi=160)
    plt.close(figure)

    print(output)


def plot_phase_shares(phase_samples, output):
    sizes = list(phase_samples)
    positions = list(range(len(sizes)))
    labels = [f"{size}×{size}" if size else "Single size" for size in sizes]
    figure, panels = plt.subplots(
        2, 1, sharex=True, figsize=(max(7, 1.35 * len(sizes)), 6), layout="constrained"
    )
    phase_styles = {
        "spa": ("#56b4e9", "//"),
        "pack": ("#f0e442", ".."),
        "codegen-device": ("#e69f00", "xx"),
        "jit-load": ("#a3a3a3", ""),
        "triton-compile": ("#56b4e9", ""),
        "triton-load-binary": ("#f0e442", "//"),
    }
    for axes, (backend, phases) in zip(panels, BREAKDOWN_PHASES.items()):
        medians = [[median(group[backend, phase]) for phase in phases]
                   for group in phase_samples.values()]
        shares = [[100 * value / sum(values) if sum(values) else 0
                   for value in values] for values in medians]
        bottoms = [0.0] * len(sizes)
        for index, phase in enumerate(phases):
            heights = [row[index] for row in shares]
            color, hatch = phase_styles[phase]
            axes.bar(
                positions, heights, bottom=bottoms, color=color, hatch=hatch,
                edgecolor="#282828", linewidth=0.5, label=PHASE_LABELS[phase],
            )
            bottoms = [bottom + height for bottom, height in zip(bottoms, heights)]
        axes.set_title(backend.capitalize(), loc="left")
        axes.set_ylim(0, 100)
        axes.set_yticks([0, 25, 50, 75, 100])
        axes.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        axes.set_ylabel("Share of measured time")
        axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    panels[-1].set_xticks(positions, labels)
    panels[-1].set_xlabel("Matrix size (rows × columns)")
    figure.suptitle("Cold SpMM JIT phase breakdown")
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(output)


def main():
    directory = Path(__file__).parent
    with (directory / "out.csv").open(newline="", encoding="utf-8") as source:
        samples, phase_samples = read_samples(source)

    plot_line_graph(samples, directory / "spruce-vs-triton-jit.png")
    plot_phase_shares(phase_samples, directory / "spruce-vs-triton-jit-phases.png")

    for size, group in samples.items():
        prefix = f"{size}×{size} " if size else ""
        for backend, timings in group.items():
            print(f"{prefix}{backend.capitalize()} median: {median(timings):.3f} ms")


if __name__ == "__main__":
    main()
