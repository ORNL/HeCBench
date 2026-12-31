#ifndef WLCPOW_REFERENCE_H
#define WLCPOW_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

// Gaussian random number of a pair of particles (four TEA rounds and Box-Muller).
// The integers are converted to single precision as in the kernel.
inline double reference_gaussian(const bool pred, const int u, const int v)
{
  unsigned v0 = pred ? u : v;
  unsigned v1 = pred ? v : u;
  unsigned sum = 0;
  for (int i = 0; i < 4; i++) {
    sum += 0x9E3779B9;
    v0 += ((v1 << 4) + 0xA341316C) ^ (v1 + sum) ^ ((v1 >> 5) + 0xC8013EA4);
    v1 += ((v0 << 4) + 0xAD90777D) ^ (v0 + sum) ^ ((v0 >> 5) + 0x7E95761E);
  }
  const double s = std::sin(M_PI * std::ldexp((double)(float)(int)v0, -31));
  const double r = std::sqrt(-2.0 * std::log(std::ldexp((double)(float)v1, -32)));
  return std::max(-4.0, std::min(r * s, 4.0));
}

// Compare the forces of one kernel run, which started from zero, with a serial
// double precision evaluation. coord and veloc hold four values per particle, bonds
// holds the partner and the type of each bond. Entry n is not computed by the kernel.
inline bool verify_wlcpow(const int n, const float *coord, const float *veloc,
                          const int *nbond, const int *bonds, const double *bond_r0,
                          const float *temp, const float *r0, const float *mu_targ,
                          const float *qp, const float *gamc, const float *gamt,
                          const float *sigc, const float *sigt,
                          const float period, const int padding,
                          const double *force_x, const double *force_y, const double *force_z)
{
  const double *force[3] = {force_x, force_y, force_z};
  // errors are relative to the summed magnitude of the terms; the mean error
  // detects small systematic errors
  const double max_tol = 2e-4, mean_tol = 1e-5;
  double max_err = 0.0, sum_err = 0.0;
  int mismatches = 0;

  for (int i = 0; i < n; i++) {
    double f[3] = {0.0, 0.0, 0.0}, mag[3] = {0.0, 0.0, 0.0};
    int v1;
    memcpy(&v1, &veloc[4*i+3], sizeof(int));

    for (int p = 0; p < nbond[i]; p++) {
      const int j = bonds[2*(i + p*padding)];
      const int t = bonds[2*(i + p*padding) + 1];
      int v2;
      memcpy(&v2, &veloc[4*j+3], sizeof(int));

      double del[3], dv[3], r2 = 0.0, vv = 0.0;
      for (int a = 0; a < 3; a++) {
        // single precision selects the same periodic image as the kernel
        float d = coord[4*i+a] - coord[4*j+a];
        if (d <= -0.5f * period) d += period;
        else if (d >= 0.5f * period) d -= period;
        del[a] = d;
        dv[a] = (double)veloc[4*i+a] - veloc[4*j+a];
        r2 += del[a] * del[a];
        vv += del[a] * dv[a];
      }
      const double ra = std::sqrt(r2);
      vv /= ra;

      const double l0 = (float)bond_r0[i + p*padding];
      const double x0 = 1.0 / r0[t];
      const double s0 = (1.0 - x0) * (1.0 - x0);
      const double wlc0 = 0.25 / s0 - 0.25 + x0;
      double kp = std::pow(l0, (double)qp[t]) * temp[t] * wlc0;
      const double mu = 0.433 * (temp[t] * (-0.25 / s0 + 0.25 + 0.5 * x0 / (s0 * (1.0 - x0))) / l0 +
                                 kp * (qp[t] + 1.0) / std::pow(l0, qp[t] + 1.0));
      const double lambda = mu / mu_targ[t];
      kp /= lambda;
      const double x = std::min(ra / (l0 * r0[t]), 0.99);
      const double rpow = std::max(std::pow(ra, qp[t] + 1.0), 0.01);

      double w[3][3];
      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
          w[a][b] = reference_gaussian(v1 > v2, v1 + a, v2 + b);
      const double trace = (w[0][0] + w[1][1] + w[2][2]) / 3.0;

      const double f_wlc = -temp[t] * (0.25 / ((1.0 - x) * (1.0 - x)) - 0.25 + x) / lambda / ra;
      const double f_pow = kp / rpow;
      const double f_c = (sigc[t] * trace - gamc[t] * vv) / ra;

      for (int a = 0; a < 3; a++) {
        double wd = -trace * del[a];
        for (int b = 0; b < 3; b++) wd += 0.5 * (w[a][b] + w[b][a]) * del[b];
        const double f_t = sigt[t] * wd / ra - gamt[t] * dv[a];
        f[a] += del[a] * (f_wlc + f_pow + f_c) + f_t;
        mag[a] += std::fabs(del[a]) * (std::fabs(f_wlc) + std::fabs(f_pow) + std::fabs(f_c)) +
                  std::fabs(f_t);
      }
    }

    for (int a = 0; a < 3; a++) {
      const double err = std::fabs(force[a][i] - f[a]);
      if (mag[a] > 0.0) {
        max_err = std::fmax(max_err, err / mag[a]);
        sum_err += err / mag[a];
      }
      if (!(err <= max_tol * mag[a])) mismatches++; // also catches NaN
    }
  }
  for (int a = 0; a < 3; a++)
    if (!(force[a][n] == 0.0)) mismatches++;

  const double mean_err = sum_err / (3.0 * n);
  const bool ok = mismatches == 0 && mean_err <= mean_tol;
  printf("Relative error of the forces: maximum %e, mean %e\n", max_err, mean_err);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

#endif
