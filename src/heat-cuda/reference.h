// Verify the L2 norm of the error against its theoretical value.
//
// The initial grid is an eigenvector of the discrete operator, so every
// timestep scales it by the constant g = 1 - 8 * r * sin^2(pi / (2 * (n + 1))).
// The error of a correct solver is therefore known in advance. It is much
// smaller than the change of the solution over the simulated time (about 1e-6),
// so the size of the norm alone does not tell if the solver works.
#ifndef HEAT_REFERENCE_H
#define HEAT_REFERENCE_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool verify(const int n, const int nsteps, const double alpha, const double length,
                   const double dt, const double r, const double norm)
{
  const double pi = acos(-1.0);
  const double s = sin(pi / (2.0 * (n + 1)));
  const double computed = pow(1.0 - 8.0 * r * s * s, nsteps);
  const double exact = exp(-2.0 * alpha * pi * pi * dt * nsteps / (length * length));

  // L2 norm of the grid sin(pi * x / length) * sin(pi * y / length)
  const double scale = 0.5 * (n + 1);
  const double expected = fabs(computed - exact) * scale;
  // rounding errors
  const double tolerance = (1e-11 + DBL_EPSILON * nsteps) * scale;
  printf("Expected error (L2norm): %e (tolerance %e)\n", expected, tolerance);

  // Test the exponent bits, as compilers may assume that there are no NaNs or
  // infinities and remove floating-point tests for them
  uint64_t bits;
  memcpy(&bits, &norm, sizeof(bits));
  if ((bits & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) return false;

  return norm <= expected + tolerance;
}

#endif
