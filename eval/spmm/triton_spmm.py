"""Triton SpMM with CSR A and row-major dense FP16 B and C."""

import argparse

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

if __package__:
    from ..common.triton_jit import compile_kernel, compiler_args
else:
    from common.triton_jit import compile_kernel, compiler_args


@triton.jit
def spmm(a_offsets, a_columns, a_values, b, c, n, BLOCK_N: tl.constexpr):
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


def compile_spmm(arch, *, jit=False, load=False):
    """Compile the SpMM kernel without running it."""
    signature = {
        "a_offsets": "*i32", "a_columns": "*i32", "a_values": "*fp16",
        "b": "*fp16", "c": "*fp16", "n": "i32", "BLOCK_N": "constexpr",
    }
    source = ASTSource(spmm, signature, constexprs={"BLOCK_N": 32})
    return compile_kernel(source, GPUTarget("cuda", arch, 32),
                          options={"num_warps": 1}, jit=jit, load=load)


if __name__ == "__main__":
    args = compiler_args(argparse.ArgumentParser(description=compile_spmm.__doc__))
    if args.jit:
        print(f"backend=triton mode=jit kernel=spmm dtype=fp16 "
              f"arch={args.arch} specialization=generic-csr-dense", flush=True)
    kernel = compile_spmm(args.arch, jit=args.jit, load=args.load)
    if args.output is not None:
        args.output.write_bytes(kernel.asm["cubin"])
