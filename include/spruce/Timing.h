#pragma once

#include "llvm/ADT/StringMap.h"

#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace spruce {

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

} // namespace spruce
