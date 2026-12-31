// Verify the S3D chemical production rates (wdot) across all grid points.
// All grid points have identical initial conditions (T = 1000, P = 1.0132e6,
// y[3] = 0.218, y[14] = 0.064, y[21] = 0.718, molwt = 1), so every grid point
// must match the double-precision reference rates for all 22 species.
#ifndef S3D_REFERENCE_H
#define S3D_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool is_finite_double(const double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

template <class real>
bool verify(const real *wdot, const int n)
{
  // Double-precision reference values for the 22 species at the fixed test state
  static const double ref[22] = {
     2.9010674761998962e-12,  1.2492136377675103e-12,  2.1967061930597827e-12,
    -1.9027634559996440e-11,  2.1623019635141829e-12,  8.8787029010541635e-15,
     9.7685248572124305e-12, -5.1158187836049825e-40,  8.8424351249210850e-14,
     1.2387905097414480e-14,  4.1177640556395683e-12,  3.0330638065254095e-12,
     2.0975001393818783e-12,  4.6794069284248111e-13, -7.2180231479354959e-12,
    -7.6179174093648401e-45, -1.0267575372483494e-35,  1.8689407380207226e-12,
     5.7577675977809496e-39,  1.3771439208370066e-13,  4.4503081286996814e-39,
     0.0
  };

  const double rtol = (sizeof(real) == sizeof(double)) ? 1e-9 : 1e-3;
  const double atol = 1e-30;
  double max_rel = 0.0;

  for (int s = 0; s < 22; s++) {
    for (int i = 0; i < n; i++) {
      const double v = (double)wdot[(size_t)s * n + i];
      if (!is_finite_double(v)) {
        printf("wdot[%d][%d] is not finite\n", s, i);
        return false;
      }
      const double err = fabs(v - ref[s]);
      const double limit = rtol * fabs(ref[s]) + atol;
      if (err > limit) {
        printf("wdot[%d][%d] = %.16e, expected %.16e (err %.3e > %.3e)\n",
               s, i, v, ref[s], err, limit);
        return false;
      }
      if (fabs(ref[s]) > atol) {
        const double rel = err / fabs(ref[s]);
        if (rel > max_rel) max_rel = rel;
      }
    }
  }

  printf("Maximum relative error: %e (tolerance %e)\n", max_rel, rtol);
  return true;
}

#endif
