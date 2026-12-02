#ifndef SPRUCE_SPRUCE_H
#define SPRUCE_SPRUCE_H

#include "llvm/ADT/StringMap.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class Tensor; // Adlet tensor

namespace spruce {

struct InputTensor {
  std::string name;
  std::string path;
  std::shared_ptr<::Tensor> adletTensor;

  InputTensor(std::string name, std::string path)
      : name(std::move(name)), path(std::move(path)) {}

  void read();
};

class Timing {
  using Clock = std::chrono::steady_clock;

  struct Entry {
    std::string label;
    double time;
  };

  Clock::time_point start;
  std::vector<Entry> entries;

public:
  Timing() : start(Clock::now()) {}
  Timing(size_t n) : start(Clock::now()) { entries.reserve(n); }

  void tick(const std::string &label);

  void print();

  class Aggregator {
    llvm::StringMap<std::vector<double>> samples;

  public:
    void iterate(int n, const std::function<Timing()> &f);

    void print();

    void saveToCSV(const std::string &path);
  };
};

// Initialize CUDA and retain device 0's primary context. Returns startup
// timings on the first successful call to initialize CUDA.
Timing init();

struct MatrixResult {
  _Float16 *basePtr = nullptr;
  _Float16 *data = nullptr;
  std::int64_t offset = 0;
  std::int64_t sizes[2] = {};
  std::int64_t strides[2] = {};
};

class Kernel {
  struct CompiledKernel;
  std::string einsum;
  std::vector<InputTensor> ins;
  std::unique_ptr<CompiledKernel> compiled;
  std::unique_ptr<_Float16[]> resultData;
  MatrixResult result;

public:
  Kernel(std::string einsum, std::vector<InputTensor> ins);
  // The benchmark's legacy source argument is ignored.
  Kernel(std::string einsum, std::string legacySource,
         std::vector<InputTensor> ins);
  ~Kernel();

  Timing compile();
  Timing run();

  // The view is valid until the next successful run or destruction.
  MatrixResult getResult() const { return result; }
};

} // namespace spruce

#endif // SPRUCE_SPRUCE_H
