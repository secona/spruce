#pragma once

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace spruce {

class Timing {
  using Clock = std::chrono::steady_clock;

public:
  struct Entry {
    std::string label;
    double time;
  };

private:
  llvm::StringMap<Clock::time_point> active;
  std::vector<Entry> entries;

public:
  Timing() = default;
  Timing(size_t n) { entries.reserve(n); }

  void start(llvm::StringRef label);
  void end(llvm::StringRef label);
  void record(llvm::StringRef label, double milliseconds);

  const std::vector<Entry> &getEntries() const { return entries; }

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
