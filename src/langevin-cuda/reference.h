// Verify the Langevin kernels against L(x) = coth(x) - 1/x in double precision
#ifndef LANGEVIN_REFERENCE_H
#define LANGEVIN_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool langevin_is_finite(const double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  // volatile: with -ffast-math the compiler may otherwise assume x is finite
  volatile uint64_t v = bits;
  return (v & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

inline bool verify(const float *a, const float *o0, const float *o1, const float *o2, int n)
{
  // Near zero coth(x) and 1/x cancel, so k0 and k1 are inaccurate there. The
  // tight bound covers |x| >= 0.01 and the loose bound covers all inputs.
  const double xmin = 0.01, tol = 1e-4, tol_all = 1e-2;
  const float *o[3] = {o0, o1, o2};
  double e[3] = {0, 0, 0}, e_all[3] = {0, 0, 0};
  int m = 0;
  for (int i = 0; i < n; i++) {
    const double x = a[i];
    const double ref = 1.0 / tanh(x) - 1.0 / x;
    const bool far = fabs(x) >= xmin;
    m += far;
    for (int k = 0; k < 3; k++) {
      const double d = o[k][i] - ref;
      e_all[k] += d * d;
      if (far) e[k] += d * d;
    }
  }

  bool ok = m > 0;
  for (int k = 0; k < 3; k++) {
    const double rmse = sqrt(e[k] / m);
    const double rmse_all = sqrt(e_all[k] / n);
    printf("RMSE of k%d: %e for |x| >= %g (tolerance %g), %e for all x (tolerance %g)\n",
           k, rmse, xmin, tol, rmse_all, tol_all);
    if (!langevin_is_finite(rmse) || rmse > tol) ok = false;
    if (!langevin_is_finite(rmse_all) || rmse_all > tol_all) ok = false;
  }
  return ok;
}

#endif
