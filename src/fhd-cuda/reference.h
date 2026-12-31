#ifndef FHD_REFERENCE_H
#define FHD_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>

// Samples are independent of each other, so a full comparison is not needed:
// evenly spaced samples are recomputed on the host in double precision.
// rfhd and ifhd hold the device results, which started from n/samples.
inline bool verify_fhd(const int samples, const int voxels,
                       const float *rmu, const float *imu,
                       const float *kx, const float *ky, const float *kz,
                       const float *x, const float *y, const float *z,
                       const float *rfhd, const float *ifhd)
{
  const int checks = std::min(samples, 256);
  const double tol = 1e-2; // the device sums all voxels in single precision
  double max_err = 0.0;
  int mismatches = 0;

  #pragma omp parallel for reduction(max:max_err) reduction(+:mismatches)
  for (int c = 0; c < checks; c++) {
    const int n = (int)((long long)c * samples / checks);
    double re = (float)n / samples;
    double im = (float)n / samples;
    double mag = 0.0;
    for (int m = 0; m < voxels; m++) {
      const double e = 2.0 * M_PI * ((double)kx[m] * x[n] + (double)ky[m] * y[n] +
                                     (double)kz[m] * z[n]);
      const double cs = std::cos(e);
      const double sn = std::sin(e);
      re += rmu[m] * cs - imu[m] * sn;
      im += imu[m] * cs + rmu[m] * sn;
      mag += std::fabs(rmu[m]) + std::fabs(imu[m]);
    }
    // the error is relative to the summed magnitude of the terms
    const double err = std::max(std::fabs(rfhd[n] - re), std::fabs(ifhd[n] - im)) / mag;
    max_err = std::max(max_err, err);
    if (!(std::fabs(rfhd[n] - re) <= tol * mag) ||
        !(std::fabs(ifhd[n] - im) <= tol * mag)) mismatches++; // also catches NaN
  }

  printf("Checked %d of %d samples: maximum relative error = %e\n", checks, samples, max_err);
  printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0;
}

#endif
