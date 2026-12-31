// Verify the GPU minimum against a double-precision CPU minimum over the same samples
#ifndef MICHALEWICZ_REFERENCE_H
#define MICHALEWICZ_REFERENCE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

inline bool michalewicz_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  // volatile: with -ffast-math the compiler may otherwise assume x is finite
  volatile uint32_t v = bits;
  return (v & 0x7f800000u) != 0x7f800000u;
}

// Every term is at most 1, so stop once the vector cannot go below 'best'
inline double michalewicz_ref(const float *x, int dim, double best)
{
  double result = 0.0;
  for (int i = 0; i < dim; i++) {
    const double a = sin((double)x[i]);
    const double b = sin((double)(i + 1) * (double)x[i] * (double)x[i] / M_PI);
    const double b2 = b * b, b4 = b2 * b2, b8 = b4 * b4;
    result += a * b8 * b8 * b4;
    if (-(result + (dim - 1 - i)) > best) break;
  }
  return -result;
}

// gpu_min: minimum found on the GPU; values: the sampled vectors (n x dim)
inline bool verify(const float gpu_min, const float *values, size_t n, int dim,
                   double trueMin)
{
  if (!michalewicz_is_finite(gpu_min)) {
    printf("Non-finite minimum\n");
    return false;
  }

  double cpu_min = 1e300;
  for (size_t v = 0; v < n; v++) {
    const double f = michalewicz_ref(values + v * dim, dim, cpu_min);
    if (f < cpu_min) cpu_min = f;
  }

  // Random sampling cannot go below the global minimum
  const double tol = 1e-4 * fmax(1.0, fabs(cpu_min));
  const bool bound_ok = gpu_min >= trueMin - tol;
  const double diff = fabs((double)gpu_min - cpu_min);
  printf("CPU minimum over %zu vectors: %f, GPU minimum: %f, |diff|: %e (tolerance %e)\n",
         n, cpu_min, gpu_min, diff, tol);
  return bound_ok && diff <= tol;
}

#endif
