"""Compile the evaluation kernels and optionally report a cold JIT sample."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import triton


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def compiler_args(parser):
    parser.add_argument("--arch", type=positive_int, default=86)
    parser.add_argument("--output", type=Path, help="Write the compiled cubin")
    parser.add_argument("--jit", action="store_true", help="Time a cold compilation")
    parser.add_argument("--load", action="store_true",
                        help="Also time loading the cubin on the matching GPU")
    args = parser.parse_args()
    if not args.jit and args.output is None:
        parser.error("--output is required unless --jit is given")
    if args.load and not args.jit:
        parser.error("--load requires --jit")
    return args


def print_timing(phase, nanoseconds):
    milliseconds = nanoseconds / 1_000_000
    print(f"phase={phase} median_ms={milliseconds:.6f} "
          f"min_ms={milliseconds:.6f} max_ms={milliseconds:.6f} n=1")


def compile_kernel(source, target, *, options=None, jit=False, load=False):
    if not jit:
        return triton.compile(source, target=target, options=options)

    if load:
        driver = triton.runtime.driver.active
        device = driver.get_current_device()
        if driver.get_current_target() != target:
            raise ValueError("--arch must match the active CUDA device for --load")

    with TemporaryDirectory(prefix="spruce-triton-jit-") as cache_dir:
        with triton.knobs.cache.scope():
            triton.knobs.cache.dir = cache_dir
            triton.knobs.cache.manager_class = None
            start = perf_counter_ns()
            kernel = triton.compile(source, target=target, options=options)
            compile_ns = perf_counter_ns() - start

    print_timing("jit-compile", compile_ns)
    if load:
        binary = kernel.asm["cubin"]
        start = perf_counter_ns()
        module, *_ = driver.utils.load_binary(
            kernel.name, binary, kernel.metadata.shared, device
        )
        load_ns = perf_counter_ns() - start
        driver.utils.unload_module(module)
        print_timing("jit-load", load_ns)
        print_timing("jit-total", compile_ns + load_ns)
    return kernel
