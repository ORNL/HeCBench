// Kernel that stores the result of each intrinsic separately, for use with
// reference::verify_each. It is not timed. All versions share it; the
// intrinsics must be declared before this file is included.

#ifndef CHECK_H
#define CHECK_H

#include "reference.h"

#ifdef SYCL_LANGUAGE_VERSION
#define CHECK_FUNC inline
#else
#define CHECK_FUNC __device__ inline
#endif

// Apply all intrinsics to the operands at index i
CHECK_FUNC
void check_element(const int i, const int n,
                   const unsigned int* input,
                         unsigned int* output)
{
  if (i >= n) return;

  const unsigned int a = input[i];
  const unsigned int b = input[n + i];
  const unsigned int c = input[2 * n + i];
  unsigned int* out = output + i;

#define CHECK_RESULT(name, args, ref)                     \
  {                                                       \
    bool pred, pred_hi, pred_lo;                          \
    (void)pred; (void)pred_hi; (void)pred_lo;             \
    *out = (unsigned int)name args;                       \
    out += n;                                             \
  }
#define CHECK_PREDICATE(name, args, ref)                  \
  {                                                       \
    bool pred = false, pred_hi = false, pred_lo = false;  \
    (void)name args;                                      \
    *out = (pred_hi ? 2 : 0) | ((pred || pred_lo) ? 1 : 0); \
    out += n;                                             \
  }
  SIMD_INTRINSICS(CHECK_RESULT)
  SIMD_PREDICATES(CHECK_PREDICATE)
#undef CHECK_PREDICATE
#undef CHECK_RESULT
}

#ifndef SYCL_LANGUAGE_VERSION
__global__
void check_intrinsics(const int n,
                      const unsigned int* input,
                            unsigned int* output)
{
  check_element(threadIdx.x + blockIdx.x * blockDim.x, n, input, output);
}
#endif

#endif
