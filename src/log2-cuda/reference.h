// Verify iterative log2 approximation RMSE against precision bound
#ifndef LOG2_REFERENCE_H
#define LOG2_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

inline bool log2_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  // volatile: with -ffast-math the compiler may otherwise assume x is finite
  volatile uint32_t v = bits;
  return (v & 0x7f800000u) != 0x7f800000u;
}

inline bool verify_rmse(const float rmse, const int prec_bits)
{
  if (!log2_is_finite(rmse)) return false;
  // RMSE <= max error = 2^(1-p) for the truncated binary expansion; the extra 2^-18
  // covers float rounding from repeated squaring (measured max error 1.9e-6 at p=23)
  const float bound = ldexpf(2.0f, -prec_bits) + ldexpf(1.0f, -18);
  return rmse <= bound;
}

#endif
