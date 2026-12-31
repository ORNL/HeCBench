// Verify the potential grid against a double-precision CPU reference
#ifndef CLENERGY_REFERENCE_H
#define CLENERGY_REFERENCE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Test the exponent bits, as compilers may assume that there are no NaNs or
// infinities and remove floating-point tests for them
inline bool is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// atoms: x, y, z and the charge of each atom
// The grid is in the plane z = 0.
inline bool verify(const float *energy, const float *atoms, const int atomcount,
                   const int width, const int height, const float gridspacing)
{
  const size_t size = (size_t)width * height;
  // check up to 500 points spread over the grid to limit the run time
  const size_t samples = size < 500 ? size : 500;
  double max_error = 0;

  for (size_t s = 0; s < samples; s++) {
    const size_t p = samples == size ? s :
                     s == 0 ? 0 : s == 1 ? size - 1 :
                     (size_t)((uint64_t)s * 2654435761u % size);
    const double x = (double)gridspacing * (p % width);
    const double y = (double)gridspacing * (p / width);
    double sum = 0, mag = 0;
    for (int i = 0; i < atomcount; i++) {
      const double dx = x - atoms[i * 4], dy = y - atoms[i * 4 + 1], dz = atoms[i * 4 + 2];
      const double e = atoms[i * 4 + 3] / sqrt(dx * dx + dy * dy + dz * dz);
      sum += e;
      mag += fabs(e);
    }
    if (!is_finite(energy[p])) {
      printf("The energy at point %zu is not finite\n", p);
      return false;
    }
    // the charges have both signs, so scale the error by the magnitudes of the terms
    max_error = fmax(max_error, fabs(energy[p] - sum) / mag);
  }

  const double tolerance = 1e-5;
  printf("Maximum relative error of %zu points: %e (tolerance %e)\n", samples, max_error, tolerance);
  return max_error <= tolerance;
}

#endif
