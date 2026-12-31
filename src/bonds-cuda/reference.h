// Verify GPU bond pricing outputs against the CPU reference
#ifndef BONDS_REFERENCE_H
#define BONDS_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool bonds_is_finite(const double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  // volatile: with -ffast-math the compiler may otherwise assume x is finite
  volatile uint64_t v = bits;
  return (v & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

template <typename ResultsStruct>
inline bool verify(const ResultsStruct &gpu, const ResultsStruct &cpu, int n)
{
  double max_rel = 0.0;
  for (int i = 0; i < n; i++) {
    const double g[4] = {
      (double)gpu.dirtyPrice[i],
      (double)gpu.accruedAmountCurrDate[i],
      (double)gpu.cleanPrice[i],
      (double)gpu.bondForwardVal[i]
    };
    const double c[4] = {
      (double)cpu.dirtyPrice[i],
      (double)cpu.accruedAmountCurrDate[i],
      (double)cpu.cleanPrice[i],
      (double)cpu.bondForwardVal[i]
    };
    for (int k = 0; k < 4; k++) {
      if (!bonds_is_finite(g[k]) || !bonds_is_finite(c[k])) {
        printf("Non-finite bond output at index %d field %d\n", i, k);
        return false;
      }
      double diff = fabs(g[k] - c[k]);
      double scale = fmax(fabs(c[k]), 1e-4);
      double rel = diff / scale;
      if (rel > max_rel) max_rel = rel;
    }
  }
  const double tol = 1e-3;
  printf("Maximum relative error over %d bonds: %e (tolerance %e)\n", n, max_rel, tol);
  return max_rel <= tol;
}

#endif
