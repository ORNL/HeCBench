#ifndef SIMPLEMOC_REFERENCE_H
#define SIMPLEMOC_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Concurrent segments update the same state flux, so their result depends on the
// order of execution. The kernel is verified on segments that run one at a time.
inline int verify_segments(const long segments)
{
  return (int)std::min(segments, 1000L);
}

// Look at the exponent bits in memory because fast-math drops NaN tests
static inline bool is_finite(const float *x)
{
  unsigned int bits;
  memcpy(&bits, x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// Serial double-precision reference for "checks" segments that run in order.
// fine_flux0 and state_flux0 hold the initial values, fine_flux and state_flux the
// device results. The formulas subtract nearly equal terms when sigT is small, so
// each error is relative to the summed magnitude of the terms (the m* variables).
inline bool verify_moc(const int checks, const int regions, const int intervals, const int egroups,
                       const int *QSR_id, const int *FAI_id,
                       const float *fine_source, const float *sigT,
                       const float *fine_flux0, const float *state_flux0,
                       const float *fine_flux, const float *state_flux)
{
  const double tol = 6e-7;
  const double dz = 0.1, zin = 0.3, weight = 0.5, mu = 0.9, mu2 = 0.3, ds = 0.7;

  const size_t size = (size_t)regions * intervals * egroups;
  std::vector<double> flux(fine_flux0, fine_flux0 + size), mflux(flux);
  std::vector<double> state(state_flux0, state_flux0 + egroups), mstate(state);

  for (int i = 0; i < checks; i++) {
    const int f = FAI_id[i];
    const size_t offset = ((size_t)QSR_id[i] * intervals + f) * egroups;
    for (int g = 0; g < egroups; g++) {
      const float *y = fine_source + offset + g;
      const double y2 = y[0];
      double c1, c2 = 0, m1, m2 = 0;
      if (f == 0) {
        const double y3 = y[egroups];
        c1 = (y3 - y2) / dz;
        m1 = (y3 + y2) / dz;
      } else if (f == intervals - 1) {
        const double y1 = y[-egroups];
        c1 = (y2 - y1) / dz;
        m1 = (y2 + y1) / dz;
      } else {
        const double y1 = y[-egroups], y3 = y[egroups];
        c1 = (y1 - y3) / (2 * dz);
        m1 = (y1 + y3) / (2 * dz);
        c2 = (y1 - 2 * y2 + y3) / (2 * dz * dz);
        m2 = (y1 + 2 * y2 + y3) / (2 * dz * dz);
      }
      const double q0 = y2 + c1 * zin + c2 * zin * zin, mq0 = y2 + m1 * zin + m2 * zin * zin;
      const double q1 = c1 + 2 * c2 * zin, mq1 = m1 + 2 * m2 * zin;

      const double s = sigT[(size_t)QSR_id[i] * egroups + g];
      const double s2 = s * s, tau = s * ds;
      const double e = -std::expm1(-tau); // evaluated as 1 - exp(-tau) on the device
      const double reuse = tau * (tau - 2) + 2 * e / (s * s2);
      const double mreuse = tau * (tau + 2) + 2 / (s * s2);

      flux[offset + g] += weight * ((q0 * tau + (s * state[g] - q0) * e) / s2 + q1 * mu * reuse +
          c2 * mu2 * (tau * (tau * (tau - 3) + 6) - 6 * e) / (3 * s2 * s2));
      mflux[offset + g] += weight * ((mq0 * tau + s * mstate[g] + mq0) / s2 + mq1 * mu * mreuse +
          m2 * mu2 * (tau * (tau * (tau + 3) + 6) + 6) / (3 * s2 * s2));

      mstate[g] = mq0 / s + mq1 * mu * (tau + 1) / s2 + m2 * mu2 * mreuse +
          mstate[g] * (1 - e) + std::fabs(state[g]);
      state[g] = q0 * e / s + q1 * mu * (tau - e) / s2 + c2 * mu2 * reuse + state[g] * (1 - e);
    }
  }

  double max_err = 0;
  size_t mismatches = 0;
  for (size_t i = 0; i < size + egroups; i++) {
    const float *dev = i < size ? &fine_flux[i] : &state_flux[i - size];
    const double err = i < size ?
      std::fabs(*dev - flux[i]) / mflux[i] :
      std::fabs(*dev - state[i - size]) / mstate[i - size];
    if (!is_finite(dev) || !(err <= tol)) mismatches++;
    max_err = std::max(max_err, err);
  }

  printf("Checked %d segments: maximum relative error = %e\n", checks, max_err);
  printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0;
}

#endif
