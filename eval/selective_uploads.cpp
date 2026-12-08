#include "spruce/CUDA.h"
#include "spruce/TileTransfer.h"
#include "spruce/Timing.h"
#include "../common/CommonSupport.h"
#include "llvm/ADT/ScopeExit.h"

#include <iostream>

using namespace spruce;

namespace {

struct Buffers {
  std::vector<__half> lhs;
  std::vector<__half> rhs;
  size_t outputElements;

  void report(int warmup, int iterations) const {
    std::cout << "upload bytes=" << (lhs.size() + rhs.size()) * sizeof(__half)
              << " download bytes=" << outputElements * sizeof(__half) << '\n';
    measureCopies(warmup, iterations);
  }

  void measureCopies(int warmup, int iterations) const {
    std::vector<__half> output(outputElements);
    DeviceTiles a(1, lhs.size()), b(1, rhs.size()), c(1, outputElements);
    // Model the output of a kernel outside the timed transfer loop.
    if (outputElements)
      CHECK_CUDA(
          cuMemsetD8(c.getTilePointer(0), 0, outputElements * sizeof(__half)));
    CHECK_CUDA(cuCtxSynchronize());

    Timing::Aggregator samples;
    auto measure = [&] {
      Timing t(2);
      t.start("upload");
      a.upload(lhs);
      b.upload(rhs);
      CHECK_CUDA(cuCtxSynchronize());
      t.end("upload");

      t.start("download");
      c.download(output);
      t.end("download");
      return t;
    };
    for (int i = 0; i < warmup; ++i)
      measure();
    samples.iterate(iterations, measure);
    samples.print();
  }
};

void benchmark(const std::vector<Tensor> &inputs, int warmup, int iterations) {
  Einsum einsum("ij,jk->ik", inputs);
  size_t outputElements = size_t(einsum.outSizes[0]) * einsum.outSizes[1];
  std::cout << "dense\n";

  Buffers buffers;
  Timing::Aggregator dense;
  auto packDense = [&] {
    Timing t(1);
    t.start("pack");
    buffers = {inputs[0].densifyHalfPrecision(false),
               inputs[1].densifyHalfPrecision(true), outputElements};
    t.end("pack");
    return t;
  };
  for (int i = 0; i < warmup; ++i)
    packDense();
  dense.iterate(iterations, packDense);

  dense.print();
  buffers.report(warmup, iterations);

  for (int size : {4, 8, 16}) {
    std::cout << size << 'x' << size << " tiles\n";
    Timing::Aggregator samples;
    auto analyzeAndPack = [&] {
      Timing t(2);
      t.start("analysis");
      SparsityPropagation spa(einsum, inputs, {size});
      t.end("analysis");

      t.start("pack");
      buffers = {spa.inputs[0].pack(inputs[0]), spa.inputs[1].pack(inputs[1]),
                 spa.output.getPackedElements()};
      t.end("pack");
      return t;
    };
    for (int i = 0; i < warmup; ++i)
      analyzeAndPack();
    samples.iterate(iterations, analyzeAndPack);
    samples.print();
    buffers.report(warmup, iterations);
  }
}

} // namespace

int main(int, char **argv) {
  int warmup = spruce::eval::strToInt(argv[1]);
  int iterations = spruce::eval::strToInt(argv[2]);

  Tensor a("A"), b("B");
  a.read(argv[3]);
  b.read(argv[4]);

  CUdevice device;
  CUcontext context;

  CHECK_CUDA(cuInit(0));
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));
  llvm::scope_exit release([&] { cuDevicePrimaryCtxRelease(device); });

  CurrentContextGuard current(context);
  benchmark({a, b}, warmup, iterations);
}
