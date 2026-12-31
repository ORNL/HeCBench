// Verify the Feynman-Kac solution against the exact analytic solution
#ifndef FEYNMAN_KAC_REFERENCE_H
#define FEYNMAN_KAC_REFERENCE_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

// The RMS error is averaged over the visited grid points only, so the number
// of visited points is checked as well.
inline bool verify(const double err, const int n_inside,
                   const double a, const double b, const int ni, const int nj)
{
  // Grid points inside the ellipse. Points within rounding error of the
  // boundary may be counted either way.
  int n_min = 0, n_max = 0;
  for (int j = 1; j <= nj; j++) {
    for (int i = 1; i <= ni; i++) {
      const double x = ((nj - j) * (-a) + (j - 1) * a) / (nj - 1);
      const double y = ((ni - i) * (-b) + (i - 1) * b) / (ni - 1);
      const double chk = (x / a) * (x / a) + (y / b) * (y / b);
      if (chk <= 1.0 - 1e-12) n_min++;
      if (chk <= 1.0 + 1e-12) n_max++;
    }
  }
  if (n_inside < n_min || n_inside > n_max) {
    printf("Visited %d points inside the ellipse, expected %d to %d\n",
           n_inside, n_min, n_max);
    return false;
  }

  uint64_t bits;
  memcpy(&bits, &err, sizeof(bits));
  if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) return false;
  // The seed is fixed, so all versions give an error of 2.27e-2
  return err >= 2.2e-2 && err <= 2.3e-2;
}

#endif
