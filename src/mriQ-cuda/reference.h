// CPU reference verification for MRI-Q
#ifndef MRIQ_REFERENCE_H
#define MRIQ_REFERENCE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool mriq_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

inline bool verify(const float *Qr, const float *Qi,
                   const float *x, const float *y, const float *z,
                   const float *kx, const float *ky, const float *kz,
                   const float *phiR, const float *phiI,
                   int numX, int numK)
{
  const double two_pi = 2.0 * 3.14159265358979323846;
  const int samples = numX < 500 ? numX : 500;
  double max_rel = 0.0;

  for (int s = 0; s < samples; s++) {
    const int idx = (samples == numX) ? s :
                    (s == 0) ? 0 : (s == 1) ? numX - 1 :
                    (int)(((uint64_t)s * 2654435761u) % (uint64_t)numX);

    if (!mriq_is_finite(Qr[idx]) || !mriq_is_finite(Qi[idx])) {
      printf("Non-finite Q at pixel %d\n", idx);
      return false;
    }

    const double xi = x[idx], yi = y[idx], zi = z[idx];
    double ref_r = 0.0, ref_i = 0.0, mag = 0.0;
    for (int k = 0; k < numK; k++) {
      const double pm = (double)phiR[k] * phiR[k] + (double)phiI[k] * phiI[k];
      const double arg = two_pi * (kx[k] * xi + ky[k] * yi + kz[k] * zi);
      ref_r += pm * cos(arg);
      ref_i += pm * sin(arg);
      mag += fabs(pm);
    }

    const double scale = fmax(mag, 1e-12);
    const double er = fabs((double)Qr[idx] - ref_r) / scale;
    const double ei = fabs((double)Qi[idx] - ref_i) / scale;
    if (er > max_rel) max_rel = er;
    if (ei > max_rel) max_rel = ei;
  }

  const double tol = 2e-6;
  printf("Maximum relative error over %d pixels: %e (tolerance %e)\n",
         samples, max_rel, tol);
  return max_rel <= tol;
}

#endif
