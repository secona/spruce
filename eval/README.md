# Spruce Evaluation

Benchmark fixtures live in `test/data` and are available through the
`eval/data` symlink. Run `bash eval/download.sh` from the repository root
to refresh the SuiteSparse matrices.

## SpMM runtime

Pass a sparse Matrix Market matrix `A` of shape `M × K` and the number of
columns `N` in the dense right operand. All runtime benchmarks generate the
same fully nonzero `K × N` matrix. Spruce and cuSPARSE produce a dense FP16
result. cuSPARSE uses CSR for `A`, dense row-major buffers for `B` and the
result, and FP32 accumulation.

```sh
for layout in clustered spread; do
  build/bin/spruce-spmm 5 30 "eval/data/spmm_${layout}.mtx" 32
  build/bin/cusparse-spmm 5 30 "eval/data/spmm_${layout}.mtx" 32
  build/bin/taco-spmm 5 30 "eval/data/spmm_${layout}.mtx" 32
  build/bin/nacho-spmm 5 30 "eval/data/spmm_${layout}.mtx" 32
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

Each runtime executable takes `WARMUP ITERATIONS` as its first two arguments.
Use `0` for no warmup; iterations must be positive. Input generation and the
result summary are outside the repeated timers.

- TACO uses CSR for `A` and dense buffers for `B` and the result, all in FP32
  on the CPU. It reports compile and assembly times separately. Its
  `prepared-multiply` includes CPU compute and copying the dense result.
- Nacho uses the existing generated FP32 CUDA SpGEMM kernel. It encodes every
  element of `B` in CSR and reports the bytes for that encoding, including
  indices and row offsets. Its `whole-multiply` includes upload, the generated
  routine, CSR download, and expansion to a dense result. Configure
  `SPRUCE_NACHO_SOURCE_DIR` as for `nacho-spgemm` to build it.

## SpGEMM runtime

From the repository root, run the native executables on the same pair of
Matrix Market files. Each takes `WARMUP ITERATIONS` first. Use `0` for no
warmup; iterations must be positive.

```sh
build/bin/spruce-spgemm 5 30 eval/data/a.mtx eval/data/b.mtx
build/bin/cusparse-spgemm 5 30 eval/data/a.mtx eval/data/b.mtx
build/bin/nacho-spgemm 5 30 eval/data/a.mtx eval/data/b.mtx
build/bin/taco-spgemm 5 30 eval/data/a.mtx eval/data/b.mtx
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
build/bin/spruce-mttkrp 0 1 \
  eval/data/mttkrp/x.tns eval/data/mttkrp/b.mtx eval/data/mttkrp/c.mtx
```

The example yields `17x2 nonzero=4 sum=28`. The executable uses the Spruce
SpGEMM timing phases.

`taco-mttkrp`, `cusparse-mttkrp`, and `nacho-mttkrp` take the same arguments.
TACO compiles the contraction directly. cuSPARSE uses FP32 SpMM on the mode-0
unfolding and the dense Khatri–Rao product. Nacho uses its generated FP32
SpGEMM kernel with the Khatri–Rao product stored in CSR. The two lowered
benchmarks prepare their matrix operands before the timed GPU operation.

Run the elementwise correctness check against a direct CPU contraction with:

```sh
cmake --build build --target check-mttkrp
build/bin/check-mttkrp eval/data/mttkrp/x.tns eval/data/mttkrp/b.mtx eval/data/mttkrp/c.mtx
```

## Cold JIT

Run the JIT-only benchmarks from the repository root. `spruce-jit` compiles and
loads one SpMM kernel without launching it. The plot sums Spruce's `spa`,
`pack`, `codegen-device`, and `jit-load` per repetition. Spruce's `jit-load`
includes driver compilation of Tile IR and loading. `spruce-total` measures the
whole `Kernel::compile()` call, including input preparation and device setup.

```sh
cmake --build build --target spruce-jit
(cd eval/jit && python -B run.py && python -B plot.py)
```

The script collects 20 cold SpMM samples per backend at each square dimension
from 32 to 2048, doubling the dimension at each step. The sparse left operand
has 12.5% density at every size. Triton specializes the dense width at compile
time and reads the CSR row lengths at runtime. Each sample uses a fresh process,
and the runner alternates which backend runs first. The CSV contains
`size,repetition,backend,phase,milliseconds`. The plotting script shows a median
line for each backend and prints the medians per size. A separate stacked bar
chart shows the median phase times as percentages of their sum for each size
and backend. The runner defaults to SM 8.6.
Pass the GPU's compute capability as the first argument if it differs, for
example `python -B eval/jit/run.py 90`.

Run the Triton SpMM entry point in a Python environment with Triton installed.
Each invocation uses a fresh temporary compiler cache and loads the cubin on
the active CUDA GPU. Triton's `triton-total` sums cubin compilation and loading.

```sh
# SpMM with CSR A, dense FP16 B and output, and FP32 accumulation.
python -B eval/jit/triton_jit.py
```

Set `--arch` to match the active GPU if its compute capability differs from 86.

## Nsight Compute

```sh
eval/run_ncu.sh --output ncu.log 0 1 eval/data/a.mtx eval/data/b.mtx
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
one of the GPU executables and pass `0 1` before the input paths.
