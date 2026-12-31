// Verify Black-Scholes GPU option prices against the CPU reference
#ifndef BLACK_SCHOLES_REFERENCE_H
#define BLACK_SCHOLES_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool bs_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  // volatile: with -ffast-math the compiler may otherwise assume x is finite
  volatile uint32_t v = bits;
  return (v & 0x7f800000u) != 0x7f800000u;
}

inline bool verify(const float *gpu, const float *cpu, int n)
{
  float max_rel = 0.0f;
  for (int i = 0; i < n; i++) {
    if (!bs_is_finite(gpu[i]) || !bs_is_finite(cpu[i])) {
      printf("Non-finite price at index %d\n", i);
      return false;
    }
    float diff = fabsf(gpu[i] - cpu[i]);
    float scale = fmaxf(fabsf(cpu[i]), 1e-4f);
    float rel = diff / scale;
    if (rel > max_rel) max_rel = rel;
  }
  const float tol = 1e-3f;
  printf("Maximum relative error over %d options: %e (tolerance %e)\n", n, max_rel, tol);
  return max_rel <= tol;
}

#endif
