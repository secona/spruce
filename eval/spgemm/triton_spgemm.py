"""CSR × CSR SpGEMM with a symbolic pass and an FP32 Triton numeric kernel."""

import argparse
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def symbolic_spgemm(a_offsets, a_columns, b_offsets, b_columns):
    """Build C's CSR structure from the host CSR indices of A and B."""
    c_offsets = [0]
    c_columns = []
    for begin, end in zip(a_offsets, a_offsets[1:]):
        columns = set()
        for k in a_columns[begin:end]:
            b_begin, b_end = b_offsets[k], b_offsets[k + 1]
            columns.update(map(int, b_columns[b_begin:b_end]))
        c_columns.extend(sorted(columns))
        c_offsets.append(len(c_columns))
    return c_offsets, c_columns


@triton.jit
def _lower_bound(indices, begin, end, columns, valid):
    lo = tl.broadcast_to(begin, columns.shape)
    hi = tl.broadcast_to(end, columns.shape)
    active = valid & (lo < hi)
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        mid = lo + (hi - lo) // 2
        key = tl.load(indices + mid, mask=active, other=0)
        advance = key < columns
        lo = tl.where(active & advance, mid + 1, lo)
        hi = tl.where(active & ~advance, mid, hi)
        active = valid & (lo < hi)
    return lo


@triton.jit
def spgemm(
    a_offsets, a_columns, a_values,
    b_offsets, b_columns, b_values,
    c_offsets, c_columns, c_values,
    BLOCK_NNZ: tl.constexpr,
):
    """Compute C values for canonical CSR inputs and the symbolic CSR structure of C.

    Launch one program per row of A. Each lane owns one output entry at a time.
    """
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK_NNZ)
    a_begin = tl.load(a_offsets + row)
    a_end = tl.load(a_offsets + row + 1)
    c_begin = tl.load(c_offsets + row)
    c_end = tl.load(c_offsets + row + 1)

    for block in range(c_begin, c_end, BLOCK_NNZ):
        slots = block + lane
        valid = slots < c_end
        columns = tl.load(c_columns + slots, mask=valid, other=0)
        acc = tl.full((BLOCK_NNZ,), 0, tl.float32)
        for entry in range(a_begin, a_end):
            k = tl.load(a_columns + entry)
            b_begin = tl.load(b_offsets + k)
            b_end = tl.load(b_offsets + k + 1)
            pos = _lower_bound(b_columns, b_begin, b_end, columns, valid)
            in_row = valid & (pos < b_end)
            b_column = tl.load(b_columns + pos, mask=in_row, other=0)
            match = in_row & (b_column == columns)
            lhs = tl.load(a_values + entry)
            rhs = tl.load(b_values + pos, mask=match, other=0)
            acc = tl.where(match, acc + lhs * rhs, acc)
        tl.store(c_values + slots, acc, mask=valid)


def compile_spgemm(arch):
    """Compile the numeric CSR kernel without running it."""
    signature = {
        "a_offsets": "*i32", "a_columns": "*i32", "a_values": "*fp32",
        "b_offsets": "*i32", "b_columns": "*i32", "b_values": "*fp32",
        "c_offsets": "*i32", "c_columns": "*i32", "c_values": "*fp32",
        "BLOCK_NNZ": "constexpr",
    }
    source = ASTSource(spgemm, signature, constexprs={"BLOCK_NNZ": 32})
    return triton.compile(source, target=GPUTarget("cuda", arch, 32),
                          options={"num_warps": 1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=compile_spgemm.__doc__)
    parser.add_argument("--arch", type=int, default=86)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(compile_spgemm(args.arch).asm["cubin"])
