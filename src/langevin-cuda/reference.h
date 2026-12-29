// Verify Langevin kernel L2 errors against the CPU reference
#ifndef LANGEVIN_REFERENCE_H
#define LANGEVIN_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

inline bool langevin_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

inline bool verify(const float e[3], int n)
{
  for (int i = 0; i < 3; i++) {
    if (!langevin_is_finite(e[i])) return false;
    float rmse = sqrtf(e[i] / (float)n);
    if (!langevin_is_finite(rmse) || rmse > 1e-2f) return false;
  }
  return true;
}

#endif
