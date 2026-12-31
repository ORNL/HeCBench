// Verify the output and the mask of a dropout kernel. The random numbers differ
// among the programming models, so check the properties of the results:
//  1. each element is either dropped (0) or kept and scaled by 1/p
//  2. the fraction of the kept elements is p in every part of the array
#ifndef DROPOUT_REFERENCE_H
#define DROPOUT_REFERENCE_H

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

// p: probability of keeping an element
inline bool verify(const char *name, const int64_t n, const float p,
                   const float *in, const float *out, const uint8_t *mask)
{
  int64_t errors = 0;
  for (int64_t i = 0; i < n; i++) {
    const float expected = mask[i] ? in[i] / p : 0.f;
    if (mask[i] > 1 || !is_finite(out[i]) ||
        fabsf(out[i] - expected) > 1e-6f * fabsf(expected)) errors++;
  }
  if (errors) printf("%s: %ld of %ld elements are wrong\n", name, (long)errors, (long)n);

  // The number of kept elements has a binomial distribution. A deviation of
  // more than six standard deviations is very unlikely.
  const int parts = n < 16 ? 1 : 16;
  bool rate_ok = true;
  for (int k = 0; k < parts; k++) {
    const int64_t begin = n * k / parts, end = n * (k + 1) / parts;
    int64_t kept = 0;
    for (int64_t i = begin; i < end; i++) kept += (mask[i] != 0);
    const double size = (double)(end - begin);
    const double limit = 6.0 * sqrt(size * p * (1.0 - p));
    if (fabs(kept - size * p) > limit) {
      printf("%s: %.4f%% of the elements in part %d are kept (expected %.4f%% +/- %.4f%%)\n",
             name, 100.0 * kept / size, k, 100.0 * p, 100.0 * limit / size);
      rate_ok = false;
    }
  }
  return errors == 0 && rate_ok;
}

#endif
