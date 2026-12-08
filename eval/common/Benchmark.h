#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace spruce::eval {

template <std::size_t Count> struct BenchmarkOptions {
  std::array<const char *, Count> paths;
  int warmup = 5;
  int iterations = 30;
  bool jit = false;
  bool help = false;
};

template <std::size_t Count>
BenchmarkOptions<Count>
benchmarkOptions(int argc, char **argv, std::string_view operands,
                 bool allowJit, std::array<const char *, Count> defaults = {}) {
  BenchmarkOptions<Count> options{defaults};
  const bool pathsOptional = defaults.front() != nullptr;
  const std::string operandUsage = pathsOptional
                                       ? " [" + std::string(operands) + "]"
                                       : " " + std::string(operands);
  const std::string usage =
      "usage: " + std::string(argv[0]) + " [--warmup N] [--iterations N]" +
      operandUsage +
      (allowJit ? "\n       " + std::string(argv[0]) + " --jit" + operandUsage
                : "");
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage << '\n';
    options.help = true;
    return options;
  }

  std::size_t paths = 0;
  bool positionalOnly = false;
  bool hasRepeatOptions = false;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (!positionalOnly && arg == "--") {
      positionalOnly = true;
    } else if (!positionalOnly &&
               (arg == "--warmup" || arg == "--iterations")) {
      if (++i == argc)
        throw std::invalid_argument(usage);
      std::string_view value(argv[i]);
      int count;
      auto end = value.data() + value.size();
      auto parsed = std::from_chars(value.data(), end, count);
      int minimum = arg == "--warmup" ? 0 : 1;
      if (parsed.ec != std::errc{} || parsed.ptr != end || count < minimum)
        throw std::invalid_argument(
            std::string(arg) +
            " requires an integer >= " + std::to_string(minimum));
      (arg == "--warmup" ? options.warmup : options.iterations) = count;
      hasRepeatOptions = true;
    } else if (!positionalOnly && allowJit && arg == "--jit") {
      options.jit = true;
    } else {
      if ((!positionalOnly && !arg.empty() && arg.front() == '-') ||
          paths == options.paths.size())
        throw std::invalid_argument(usage);
      options.paths[paths++] = argv[i];
    }
  }
  if ((paths != Count && !(paths == 0 && pathsOptional)) ||
      (options.jit && hasRepeatOptions))
    throw std::invalid_argument(usage);
  return options;
}

using BenchmarkClock = std::chrono::steady_clock;
using BenchmarkSample = std::vector<std::pair<std::string, double>>;

inline double
elapsedMilliseconds(BenchmarkClock::time_point start,
                    BenchmarkClock::time_point stop = BenchmarkClock::now()) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

class BenchmarkResults {
  std::map<std::string, std::vector<double>> samples;

public:
  void add(const std::string &phase, double milliseconds) {
    samples[phase].push_back(milliseconds);
  }

  void add(const BenchmarkSample &sample) {
    for (const auto &[phase, milliseconds] : sample)
      add(phase, milliseconds);
  }

  void print() const {
    for (const auto &[phase, values] : samples) {
      auto sorted = values;
      std::sort(sorted.begin(), sorted.end());
      const std::size_t middle = sorted.size() / 2;
      const double median =
          (sorted[(sorted.size() - 1) / 2] + sorted[middle]) / 2;
      std::cout << "phase=" << phase << " median_ms=" << median
                << " min_ms=" << sorted.front() << " max_ms=" << sorted.back()
                << " n=" << sorted.size() << '\n';
    }
  }
};

template <std::size_t Count, typename Measure>
void benchmark(const BenchmarkOptions<Count> &options,
               BenchmarkResults &results, Measure measure) {
  for (int i = 0; i < options.warmup; ++i)
    measure();
  for (int i = 0; i < options.iterations; ++i)
    results.add(measure());
}

} // namespace spruce::eval
