"""Dense row-major matrix multiplication with FP16 inputs and output."""

import argparse

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

if __package__:
    from .common.triton_jit import compile_kernel, compiler_args, positive_int
else:
    from common.triton_jit import compile_kernel, compiler_args, positive_int


@triton.jit
def matmul(
    a, b, output,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Multiply contiguous A[M, K] and B[K, N] with one program per output block."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)

    for block in range(tl.cdiv(K, BLOCK_K)):
        ks = block * BLOCK_K + inner
        lhs = tl.load(a + rows[:, None].to(tl.int64) * K + ks[None, :],
                      mask=(rows[:, None] < M) & (ks[None, :] < K), other=0)
        rhs = tl.load(b + ks[:, None].to(tl.int64) * N + cols[None, :],
                      mask=(ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(lhs, rhs, acc)

    tl.store(output + rows[:, None].to(tl.int64) * N + cols[None, :],
             acc.to(tl.float16), mask=(rows[:, None] < M) & (cols[None, :] < N))


def compile_matmul(arch, *, m=128, n=128, k=128, jit=False, load=False):
    """Compile a specialization for a CUDA architecture without running it."""
    constants = {"M": m, "N": n, "K": k, "BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}
    signature = {"a": "*fp16", "b": "*fp16", "output": "*fp16"}
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(matmul, signature, constexprs=constants)
    return compile_kernel(source, GPUTarget("cuda", arch, 32), jit=jit, load=load)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=compile_matmul.__doc__)
    parser.add_argument("--m", type=positive_int, default=128)
    parser.add_argument("--n", type=positive_int, default=128)
    parser.add_argument("--k", type=positive_int, default=128)
    args = compiler_args(parser)
    if args.jit:
        print(f"backend=triton mode=jit kernel=matmul dtype=fp16 "
              f"arch={args.arch} m={args.m} n={args.n} k={args.k}", flush=True)
    kernel = compile_matmul(args.arch, m=args.m, n=args.n, k=args.k,
                            jit=args.jit, load=args.load)
    if args.output is not None:
        args.output.write_bytes(kernel.asm["cubin"])
