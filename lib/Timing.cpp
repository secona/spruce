#include "spruce/Timing.h"

#include "llvm/ADT/STLExtras.h"

#include <fstream>
#include <iostream>

namespace {

double median(std::vector<double> v) {
  const size_t n = v.size();
  const size_t mid = n / 2;

  std::nth_element(v.begin(), v.begin() + mid, v.end());

  if (n % 2 == 1) {
    return v[mid];
  }

  const double lower_mid = *std::max_element(v.begin(), v.begin() + mid);
  return lower_mid + (v[mid] - lower_mid) / 2.0;
}

} // namespace

namespace spruce {

// -----------------------------------------------------------------------------
// Timing
// -----------------------------------------------------------------------------

void Timing::tick(const std::string &label) {
  auto now = Clock::now();
  double elapsed =
      std::chrono::duration<double, std::milli>(now - start).count();

  start = now;
  entries.push_back({label, elapsed});
}

void Timing::print() {
  for (auto &[label, time] : entries) {
    std::cout << label << ": " << time << " ms\n";
  }
}

void Timing::Aggregator::iterate(int n, const std::function<Timing()> &f) {
  for (int i = 0; i < n; ++i) {
    Timing t = f();
    for (const auto &[label, time] : t.entries) {
      samples[label].push_back(time);
    }
  }
}

void Timing::Aggregator::print() {
  std::cout << "-- Timing::Aggregator --" << "\n";
  for (auto &[key, times] : samples) {
    double m = median(times);
    std::cout << std::string_view(key) << ": " << "median=" << m << " ms "
              << "n=" << times.size() << "\n";
  }
}

void Timing::Aggregator::saveToCSV(const std::string &path) {
  std::ofstream out(path);

  out << "label,iter,time\n";

  for (const auto &[label, times] : samples) {
    for (const auto &[index, time] : llvm::enumerate(times)) {
      out << std::string_view(label) << ',' << index << ',' << time << '\n';
    }
  }
}

} // namespace spruce
