#include "spruce/CUDA.h"
#include "spruce/TileTransfer.h"
#include "spruce/Timing.h"
#include "llvm/ADT/ScopeExit.h"

#include <iostream>

using namespace spruce;

namespace {

struct Buffers {
  std::vector<__half> lhs;
  std::vector<__half> rhs;
  size_t outputElements;

  void report() const {
    std::cout << "upload bytes=" << (lhs.size() + rhs.size()) * sizeof(__half)
              << " download bytes=" << outputElements * sizeof(__half) << '\n';
    measureCopies();
  }

  void measureCopies() const {
    std::vector<__half> output(outputElements);
    DeviceTiles a(1, lhs.size()), b(1, rhs.size()), c(1, outputElements);
    // Model the output of a kernel outside the timed transfer loop.
    if (outputElements)
      CHECK_CUDA(
          cuMemsetD8(c.getTilePointer(0), 0, outputElements * sizeof(__half)));
    CHECK_CUDA(cuCtxSynchronize());

    Timing::Aggregator samples;
    samples.iterate(10, [&] {
      Timing t;
      a.upload(lhs);
      b.upload(rhs);
      CHECK_CUDA(cuCtxSynchronize());
      t.tick("upload");
      c.download(output);
      t.tick("download");
      return t;
    });
    samples.print();
  }
};

void benchmark(const std::vector<Tensor> &inputs) {
  Einsum einsum("ij,jk->ik", inputs);
  size_t outputElements = size_t(einsum.outSizes[0]) * einsum.outSizes[1];
  std::cout << "dense\n";

  Buffers buffers;
  Timing::Aggregator dense;
  dense.iterate(5, [&] {
    Timing t;
    buffers = {inputs[0].densifyHalfPrecision(false),
               inputs[1].densifyHalfPrecision(true), outputElements};
    t.tick("pack");
    return t;
  });

  dense.print();
  buffers.report();

  for (int size : {4, 8, 16}) {
    std::cout << size << 'x' << size << " tiles\n";
    Timing::Aggregator samples;
    samples.iterate(5, [&] {
      Timing t;
      SparsityPropagation spa(einsum, inputs, {size});
      t.tick("analysis");
      buffers = {spa.inputs[0].pack(inputs[0]), spa.inputs[1].pack(inputs[1]),
                 spa.output.getPackedElements()};
      t.tick("pack");
      return t;
    });
    samples.print();
    buffers.report();
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: spruce-selective-uploads A.mtx B.mtx\n";
    return 1;
  }

  Tensor a("A"), b("B");
  a.read(argv[1]);
  b.read(argv[2]);

  CUdevice device;
  CUcontext context;

  CHECK_CUDA(cuInit(0));
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));
  llvm::scope_exit release([&] { cuDevicePrimaryCtxRelease(device); });

  CurrentContextGuard current(context);
  benchmark({a, b});
}
