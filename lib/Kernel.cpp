#include "spruce/Kernel.h"
#include "spruce/Codegen.h"
#include "spruce/CUDA.h"
#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Dialect/Spruce/Transforms/Passes.h"
#include "spruce/Pipelines/SprucePipeline.h"

#include "adlet/graph.hpp"
#include "taco/tensor.h"

#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cuda.h>
#include <memory>
#include <stdexcept>
#include <utility>

namespace spruce {

// -----------------------------------------------------------------------------
// InputTensor
// -----------------------------------------------------------------------------

void InputTensor::read() {
  taco::Tensor<double> matrix(taco::read(path, taco::Sparse));
  const std::vector<int> &shape = matrix.getDimensions();

  std::vector<SparsityVector> sparsities(2);
  for (const auto &[crd, v] : matrix) {
    if (v == 0.0)
      continue;
    sparsities[0].set(crd[0]);
    sparsities[1].set(crd[1]);
  }

  adletTensor = std::make_shared<::Tensor>(shape, sparsities, name);
}

// -----------------------------------------------------------------------------
// Kernel
// -----------------------------------------------------------------------------

namespace {
struct CurrentContext {
  explicit CurrentContext(CUcontext context) {
    CHECK_CUDA(cuCtxPushCurrent(context));
  }
  ~CurrentContext() {
    CUcontext popped;
    cuCtxPopCurrent(&popped);
  }
};
} // namespace

struct Kernel::CompiledKernel {
  std::unique_ptr<Codegen> codegen;
  Codegen::LaunchFn launch = nullptr;
  CUdevice device{};
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  CUdeviceptr output = 0;

  ~CompiledKernel() {
    if (!context)
      return;
    if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
      if (output)
        cuMemFree(output);
      if (module)
        cuModuleUnload(module);
      CUcontext popped;
      cuCtxPopCurrent(&popped);
    }
    cuDevicePrimaryCtxRelease(device);
  }
};

Kernel::Kernel(std::string einsum, std::string src,
               std::vector<InputTensor> ins)
    : einsum(einsum), mlirSrc(src), ins(ins), mlirContext([]() {
        mlir::DialectRegistry registry;
        registry.insert<mlir::spruce::SpruceDialect>();
        mlir::registerAllDialects(registry);
        mlir::registerAllExtensions(registry);
        mlir::registerAllGPUToLLVMIRTranslations(registry);
        mlir::registerAllToLLVMIRTranslations(registry);
        mlir::registerBuiltinDialectTranslation(registry);
        return mlir::MLIRContext(registry);
      }()) {}

Kernel::~Kernel() { std::free(result.basePtr); }

Timing Kernel::compile() {
  Timing t(5);

  // ---------------------------------------------------------------------------
  // SPA Analysis
  // ---------------------------------------------------------------------------

  std::vector<std::shared_ptr<adlet::Tensor>> inputs(ins.size());
  std::transform(ins.begin(), ins.end(), inputs.begin(),
                 [](const InputTensor &t) {
                   return std::make_shared<adlet::Tensor>(
                       t.adletTensor->sizes, t.adletTensor->sparsities, t.name);
                 });

  // runSparsityAnalysis(inputs, einsum);

  if (inputs.size() != 2 || inputs[0]->sizes.size() != 2 ||
      inputs[1]->sizes.size() != 2)
    throw std::runtime_error("SpGEMM requires two matrices");
  if (inputs[0]->sizes[1] != inputs[1]->sizes[0])
    throw std::runtime_error(
        "SpGEMM input matrices have incompatible inner dimensions");

  int rows = inputs[0]->sizes[0];
  int cols = inputs[1]->sizes[1];

  auto out =
      std::make_shared<adlet::Tensor>(std::vector<int>{rows, cols}, "out");

  auto op = std::make_shared<adlet::Einsum>(inputs, out, einsum);

  auto graph = adlet::Graph::build_graph(inputs, out, {op});
  graph.run_propagation();

  t.tick("spa");

  llvm::ExitOnError exitOnError;

  auto next = std::make_unique<CompiledKernel>();
  auto jit = exitOnError(llvm::orc::LLJITBuilder().create());
  next->codegen = std::make_unique<Codegen>(std::move(jit));
  next->launch = next->codegen->codegenHost();
  t.tick("codegen-host");

  std::string ptx = next->codegen->codegenDevice();
  t.tick("codegen-device");

  CHECK_CUDA(cuInit(0));
  CHECK_CUDA(cuDeviceGet(&next->device, 0));
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&next->context, next->device));
  CurrentContext current(next->context);
  CHECK_CUDA(cuModuleLoadData(&next->module, ptx.c_str()));
  CHECK_CUDA(cuModuleGetFunction(&next->function, next->module, "add"));
  CHECK_CUDA(cuMemAlloc(&next->output, sizeof(std::int32_t)));
  compiled = std::move(next);
  t.tick("load");

  return t;
}

Timing Kernel::run() {
  Timing t(1);

  if (!compiled)
    throw std::logic_error("Kernel::run requires a compiled kernel");

  CurrentContext current(compiled->context);
  // Exercise the generated scalar add until codegen accepts tensor operands.
  CHECK_CUDA(static_cast<CUresult>(compiled->launch(
      reinterpret_cast<void *>(&cuLaunchKernel), compiled->function, 2, 3,
      compiled->output)));
  CHECK_CUDA(cuStreamSynchronize(nullptr));
  std::int32_t sum;
  CHECK_CUDA(cuMemcpyDtoH(&sum, compiled->output, sizeof(sum)));
  if (sum != 5)
    throw std::runtime_error("generated add kernel returned " + std::to_string(sum));

  t.tick("run");
  return t;
}

} // namespace spruce
