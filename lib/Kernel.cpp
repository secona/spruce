#include "spruce/Kernel.h"
#include "spruce/Codegen.h"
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
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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

  auto jit = exitOnError(llvm::orc::LLJITBuilder().create());
  auto addFn = codegenHost(jit);

  std::cout << addFn(1, 1) << "\n";

  t.tick("codegen-host");

  return t;
}

Timing Kernel::run() {
  Timing t(1);

  t.tick("run");
  return t;
}

} // namespace spruce
