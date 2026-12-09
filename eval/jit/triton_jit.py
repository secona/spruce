"""Time cold compilation and GPU loading of Triton SpMM."""

import argparse
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def compiler_args(parser):
    parser.add_argument("size", type=positive_int, nargs="?", default=32,
                        help="Square matrix dimension")
    parser.add_argument("--arch", type=positive_int, default=86)
    return parser.parse_args()


def print_timing(phase, nanoseconds):
    milliseconds = nanoseconds / 1_000_000
    print(f"triton,{phase},{milliseconds:.6f}")


def compile_kernel(source, target, *, options=None):
    driver = triton.runtime.driver.active
    device = driver.get_current_device()
    if driver.get_current_target() != target:
        raise ValueError("--arch must match the active CUDA device")

    with TemporaryDirectory(prefix="spruce-triton-jit-") as cache_dir:
        with triton.knobs.cache.scope():
            triton.knobs.cache.dir = cache_dir
            triton.knobs.cache.manager_class = None

            # -- Time triton.compile
            start = perf_counter_ns()
            kernel = triton.compile(source, target=target, options=options)
            triton_compile_ns = perf_counter_ns() - start
    print_timing("triton-compile", triton_compile_ns)

    # -- Time loading binary
    start = perf_counter_ns()
    binary = kernel.asm["cubin"]
    module, *_ = driver.utils.load_binary(
        kernel.name, binary, kernel.metadata.shared, device
    )
    load_binary_ns = perf_counter_ns() - start
    driver.utils.unload_module(module)

    # -- Time total
    print_timing("triton-load-binary", load_binary_ns)
    print_timing("triton-total", triton_compile_ns + load_binary_ns)


@triton.jit
def spmm(a_offsets, a_columns, a_values, b, c, n: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    begin = tl.load(a_offsets + row)
    end = tl.load(a_offsets + row + 1)
    acc = tl.full((BLOCK_N,), 0, tl.float32)
    for entry in range(begin, end):
        k = tl.load(a_columns + entry).to(tl.int64)
        lhs = tl.load(a_values + entry).to(tl.float32)
        rhs = tl.load(b + k * n + cols, cols < n, other=0).to(tl.float32)
        acc += lhs * rhs
    tl.store(c + row * n + cols, acc, cols < n)


def compile_spmm(arch, size):
    """Compile and load the SpMM kernel without launching it."""
    signature = {
        "a_offsets": "*i32", "a_columns": "*i32", "a_values": "*fp16",
        "b": "*fp16", "c": "*fp16", "n": "constexpr", "BLOCK_N": "constexpr",
    }
    source = ASTSource(spmm, signature, constexprs={"n": size, "BLOCK_N": 32})
    compile_kernel(source, GPUTarget("cuda", arch, 32), options={"num_warps": 1})


if __name__ == "__main__":
    args = compiler_args(argparse.ArgumentParser(description=compile_spmm.__doc__))
    compile_spmm(args.arch, args.size)
