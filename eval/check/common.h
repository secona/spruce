#include <cmath>
#include <cstdlib>
#include <iostream>

constexpr float aTol = 1e-3f;
constexpr float rTol = 1e-2f;

inline void assertCorrect(const float value, const float reference, int row,
                          int col, const char *referenceName = "cuSPARSE") {
  if (!std::isfinite(value) || !std::isfinite(reference) ||
      std::abs(value - reference) > aTol + rTol * std::abs(reference)) {
    std::cerr << "Mismatch at (" << row << ", " << col << "):";
    std::cerr << "Spruce=" << value << ", " << referenceName << '=' << reference
              << '\n';
    exit(80);
  }
}
