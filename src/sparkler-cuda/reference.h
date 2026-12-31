#ifndef SPARKLER_REFERENCE_H
#define SPARKLER_REFERENCE_H

#include <cstddef>
#include <vector>

// Row i of an input matrix is one in every (1 + i % 499)-th of the k columns and zero
// elsewhere, so entry (r, c) of the product counts the common multiples of two strides
// in [0, k). The counts are small integers, which single precision holds exactly.
// Returns the number of entries of the m x n product that differ.
inline size_t count_mismatches(const float *product, size_t ld, size_t m, size_t n, size_t k,
                               size_t base_left, size_t base_right) {
  const size_t num_strides = 499;
  std::vector<float> count(num_strides);
  size_t mismatches = 0;

  for (size_t c = 0; c < n; ++c) {
    const size_t stride2 = 1 + (c + base_right) % num_strides;
    for (size_t i = 0; i < num_strides; ++i) {
      size_t a = i + 1, b = stride2; // greatest common divisor
      while (b) { const size_t t = a % b; a = b; b = t; }
      count[i] = 1 + (k - 1) / ((i + 1) / a * stride2);
    }
    for (size_t r = 0; r < m; ++r) {
      if (!(product[r + ld * c] == count[(r + base_left) % num_strides]))
        ++mismatches; // also catches NaN
    }
  }
  return mismatches;
}

#endif
