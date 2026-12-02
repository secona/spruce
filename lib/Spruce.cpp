#include "spruce/CUDA.h"
#include "spruce/Spruce.h"
#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/Codegen.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Dialect/Spruce/Transforms/Passes.h"
#include "spruce/Pipelines/SprucePipeline.h"

#include "taco/tensor.h"

#include "adlet/graph.hpp"

#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>

namespace spruce {

void init() {
  CuDriver driver;

  CuDevice device;
  device.driver = driver;
  device.init();

  initializeCodegen();
}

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

  // ---------------------------------------------------------------------------
  // Lowering MLIR
  // ---------------------------------------------------------------------------

  auto module =
      mlir::parseSourceString<mlir::ModuleOp>(mlirSrc, &mlirContext);
  if (!module)
    throw std::runtime_error("Failed to parse the built-in Spruce kernel");

  mlir::PassManager pm(&mlirContext);
  pm.addPass(mlir::spruce::createAttachSparsityPass(ins, out));
  mlir::spruce::buildSprucePipeline(pm);
  if (pm.run(*module).failed())
    throw std::runtime_error("Failed to lower the built-in Spruce kernel");

  t.tick("mlir");

  // ---------------------------------------------------------------------------
  // Translate to LLVM
  // ---------------------------------------------------------------------------

  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  auto optPipeline = mlir::makeOptimizingTransformer(
      /*optLevel=*/3, /*sizeLevel=*/0,
      /*targetMachine=*/nullptr);
  std::vector<llvm::StringRef> sharedLibs = {SPRUCE_CUDA_RUNTIME_LIBRARY};
  mlir::ExecutionEngineOptions options;
  options.transformer = optPipeline;
  options.sharedLibPaths = sharedLibs;

  auto maybeEngine = mlir::ExecutionEngine::create(*module, options);
  if (!maybeEngine)
    throw std::runtime_error(llvm::toString(maybeEngine.takeError()));
  engine = std::move(*maybeEngine);

  engine->initialize();
  auto maybeSpgemm = engine->lookupPacked("spgemm");
  if (!maybeSpgemm)
    throw std::runtime_error(llvm::toString(maybeSpgemm.takeError()));
  kernelFn = *maybeSpgemm;

  t.tick("execution-engine");

  return t;
}

Timing Kernel::run() {
  Timing t(1);

  // ---------------------------------------------------------------------------
  // Invoke
  // ---------------------------------------------------------------------------

  auto pack = [](const InputTensor &input, std::vector<_Float16> &data) {
    taco::Tensor<double> matrix(taco::read(input.path, taco::Sparse));
    const auto &shape = input.adletTensor->sizes;
    if (matrix.getDimensions() != shape)
      throw std::runtime_error("matrix dimensions changed for " + input.name);

    int64_t rows = shape[0], cols = shape[1];
    data.resize(rows * cols);
    for (const auto &[crd, value] : matrix)
      data[crd[0] * cols + crd[1]] = static_cast<_Float16>(value);

    return StridedMemRefType<_Float16, 2>{
        data.data(), data.data(), 0, {rows, cols}, {cols, 1}};
  };

  std::vector<_Float16> aData, bData;
  auto a = pack(ins[0], aData);
  auto b = pack(ins[1], bData);
  StridedMemRefType<_Float16, 2> c{};

  void *args[] = {
      &a.basePtr, &a.data, &a.offset,
      &a.sizes[0], &a.sizes[1], &a.strides[0], &a.strides[1],
      &b.basePtr, &b.data, &b.offset,
      &b.sizes[0], &b.sizes[1], &b.strides[0], &b.strides[1],
      &c,
  };

  kernelFn(args);

  std::free(result.basePtr);
  result = c;

  t.tick("run");
  return t;
}

} // namespace spruce
