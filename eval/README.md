# Spruce Evaluation

## SpMM runtime

Pass a sparse Matrix Market matrix `A` of shape `M × K` and the number of
columns `N` in the dense right operand. All runtime benchmarks generate the
same fully nonzero `K × N` matrix. Spruce and cuSPARSE produce a dense FP16
result. cuSPARSE uses CSR for `A`, dense row-major buffers for `B` and the
result, and FP32 accumulation.

```sh
for layout in clustered spread; do
  build/bin/spruce-spmm "eval/data/spmm_${layout}.mtx" 32
  build/bin/cusparse-spmm "eval/data/spmm_${layout}.mtx" 32
  build/bin/taco-spmm "eval/data/spmm_${layout}.mtx" 32
  build/bin/nacho-spmm "eval/data/spmm_${layout}.mtx" 32
done
```

Both examples have eight nonzeros in `A`. The clustered case references a
single group of eight columns, so SPA is expected to keep 4 of 16 RHS tiles
(512 of 2048 bytes). The spread case references columns in all four groups
and should keep all 16 tiles. Both results should have shape `16 × 32`,
256 nonzeros, and sum 160.

- `rhs_tile_fraction` is the fraction of RHS tiles kept by SPA.
  `rhs_packed_bytes` includes tile padding. Compare it with
  `rhs_dense_bytes`, the size of the unpadded dense buffer.
- `spa` measures sparsity analysis and schedule construction, and `pack`
  measures host packing. `first-result` includes setup and the first run.
  `whole-multiply` subtracts Spruce's measured compiler phases.
- `prepared-multiply` includes copies to and from the GPU and, for Spruce,
  output reconstruction. Use Nsight Compute for Spruce kernel profiling.
  The byte counts describe the buffers transferred, independent of
  the kernel's memory traffic.

The executables take `--warmup N` and `--iterations N` (defaults 5 and 30).
Input generation and the result summary are outside the repeated timers.

- TACO uses CSR for `A` and dense buffers for `B` and the result, all in FP32
  on the CPU. It reports compile and assembly times separately. Its
  `prepared-multiply` includes CPU compute and copying the dense result.
- Nacho uses the existing generated FP32 CUDA SpGEMM kernel. It encodes every
  element of `B` in CSR and reports the bytes for that encoding, including
  indices and row offsets. Its `whole-multiply` includes upload, the generated
  routine, CSR download, and expansion to a dense result. Configure
  `SPRUCE_NACHO_SOURCE_DIR` as for `nacho-spgemm` to build it.

For a cold compilation comparison, use Spruce's `--jit` and the Triton SpMM
compiler entry point. Triton generates a kernel with CSR `A`, dense FP16
`B` and output, and FP32 accumulation. Add `--load` on the target GPU to
include cubin loading. Set `SPRUCE_ENABLE_TRITON=ON` to build the
`triton-spmm` cubin target.

```sh
build/bin/spruce-spmm --jit eval/data/spmm_clustered.mtx 32
python -B eval/triton_spmm.py --jit --arch 86
```

## SpGEMM runtime

From the repository root, run the native executables on the same pair of
Matrix Market files. Each takes `--warmup N` and `--iterations N`, with
defaults of 5 and 30.

```sh
build/bin/spruce-spgemm eval/data/a.mtx eval/data/b.mtx
build/bin/cusparse-spgemm eval/data/a.mtx eval/data/b.mtx
build/bin/nacho-spgemm eval/data/a.mtx eval/data/b.mtx
build/bin/taco-spgemm eval/data/a.mtx eval/data/b.mtx
```

The output gives the median, minimum, maximum, and sample count for each
phase in milliseconds. Matrix parsing and the final result summary happen
outside the timers.

- **Whole multiply** measures the wall time from parsed host inputs to a host
  result, including the work needed to prepare it. cuSPARSE and Nacho do this
  on each repetition. Spruce and TACO report their first result time and a
  setup-inclusive sample with the measured compiler phases subtracted.
- **Prepared multiply** measures repeated runs with a compiled Spruce layout
  or a compiled and assembled TACO tensor. Spruce still uploads, downloads,
  and unpacks each result. TACO measures its CPU compute and CSR copy, and
  reports assembly separately.
- **GPU time** uses CUDA events on the default stream for cuSPARSE and Nacho.
  cuSPARSE reports the interval from the first workspace query through CSR
  output, and Nacho reports the generated routine. Use Nsight Compute for
  Spruce kernel profiling.
  These intervals can include gaps between GPU kernels.

Spruce returns dense FP16. cuSPARSE and Nacho return FP32 CSR on the GPU,
and TACO uses FP32 CSR on the CPU. The output identifies each configuration.

## Sparse MTTKRP

`spruce-mttkrp` computes `ijk,jr,kr->ir` for a sparse `I × J × K` tensor `X`
and factor matrices `B` (`J × R`) and `C` (`K × R`). The result is a dense
FP16 `I × R` matrix. Spruce contracts the two reduction axes directly.

Pass `X` as a `.tns` file with space-separated, 1-based `i j k value` rows.
The largest coordinate on each axis determines the tensor shape. Pass `B`
and `C` as real Matrix Market files.

```sh
build/bin/spruce-mttkrp --warmup 0 --iterations 1 \
  test/data/mttkrp/x.tns test/data/mttkrp/b.mtx test/data/mttkrp/c.mtx
```

The example yields `17x2 nonzero=4 sum=28`. The executable uses the Spruce
SpGEMM timing phases and also accepts `--jit` for a cold compilation sample.

## Cold JIT

Each `--jit` invocation produces one sample. Spruce disables the CUDA JIT
cache and reports Tile IR generation and driver compilation/loading.
Sparsity analysis, packing, and GPU buffer setup have separate timings.
Triton compiles with a fresh temporary cache. Use `--load` on the same GPU
to include Triton's cubin and function loading in the comparison.

```sh
# Dense FP16 case with M=16, N=8, K=8.
build/bin/spruce-spgemm --jit eval/data/a_ones.mtx eval/data/b_ones.mtx
python -B eval/triton_matmul.py --jit --load --m 16 --n 8 --k 8

# Sparse case. The Triton FP32 CSR numeric kernel is shape-generic.
build/bin/spruce-spgemm --jit eval/data/a.mtx eval/data/b.mtx
python -B eval/spgemm/triton_spgemm.py --jit --load
```

Set `--arch` to the target compute capability if it differs from 86.
Omit `--load` for Triton compile-only timing on a host without a GPU.
The sparse Triton compile measurement covers the numeric kernel.
Its host symbolic pass is separate from compilation.

## Nsight Compute

```sh
eval/run_ncu.sh --output ncu.log eval/data/a.mtx eval/data/b.mtx
python3 eval/parse_ncu.py ncu.log
```

The script profiles one multiply each for Spruce, cuSPARSE, and Nacho. It
writes their raw profiler output, benchmark phase timings, and diagnostics
to one log, replacing any previous log at that path. The default is
`ncu.log` in the current directory. Set `SPRUCE_BIN_DIR` if the binaries are
outside `build/bin`. Profiling requires Nsight Compute and a compatible
CUDA driver.

The parser prints each profiled kernel launch under its backend. It reads
saved terminal output in the same format and uses only the Python standard
library. GPU duration comes from the profiler's per-launch metric and is
displayed in microseconds. Missing metrics appear as `N/A`.

```text
Spruce
  [0] add
      GPU duration: 5.440 µs
      Block: (128, 1, 1)  Grid: (500, 1, 1)
      Registers/thread: 37  Shared memory: 0 B static, 0 B dynamic
      Theoretical occupancy: 100%
```

For a timeline of launches and copies, use `nsys profile --trace=cuda` with
one of the GPU executables and pass `--warmup 0 --iterations 1`.
