#ifndef REFERENCE_H_
#define REFERENCE_H_

#include <cmath>
#include <cstdio>

// Compute the count, mean, and the sums of the 2nd, 3rd, and 4th powers of the
// deviations from the mean with the two-pass definition in double precision, and
// compare them with the single-pass, single-precision result from the device.
// The errors of the sums are relative to n * sigma^k, because the third sum is
// close to zero for a symmetric distribution. Correct kernels have errors of
// about 1e-7.
inline bool verify(const storeElement *elem, int n, const kurtosisResult &r)
{
  double mean = 0, m2 = 0, m3 = 0, m4 = 0;
  for (int i = 0; i < n; i++) mean += elem[i].value;
  mean /= n;
  for (int i = 0; i < n; i++) {
    double d = elem[i].value - mean;
    m2 += d * d;
    m3 += d * d * d;
    m4 += d * d * d * d;
  }

  double sigma = std::sqrt(m2 / n);
  double err[4] = { std::fabs(r.mean - mean) / std::fabs(mean),
                    std::fabs(r.m2 - m2) / m2,
                    std::fabs(r.m3 - m3) / (n * sigma * sigma * sigma),
                    std::fabs(r.m4 - m4) / m4 };
  printf("Relative errors of mean, m2, m3, m4: %e %e %e %e\n",
         err[0], err[1], err[2], err[3]);

  bool ok = r.count == n;
  for (int k = 0; k < 4; k++) {
    // NaN and infinity have all the exponent bits set
    volatile union { double d; unsigned long long u; } x;
    x.d = err[k];
    if (((x.u >> 52) & 0x7ff) == 0x7ff || err[k] > 1e-5) ok = false;
  }
  return ok;
}

#endif
