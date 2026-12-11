#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

constexpr float aTol = 1e-3f;
constexpr float rTol = 1e-2f;

inline void assertCorrect(const float actual, const float reference, int row,
                          int col, const char *referenceName = "cuSPARSE") {
  if (!std::isfinite(actual) || !std::isfinite(reference) ||
      std::abs(actual - reference) > aTol + rTol * std::abs(reference)) {
    std::cerr << "Mismatch at (" << row << ", " << col << "): Spruce="
              << actual << ", " << referenceName << '=' << reference << '\n';
    std::cerr << "CHECK_MISMATCH\t" << row << '\t' << col << '\t'
              << std::setprecision(9) << actual << '\t' << reference << '\n';
    exit(80);
  }
}
