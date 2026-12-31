#ifndef D2Q9_BGK_REFERENCE_H
#define D2Q9_BGK_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Number of time steps to verify: all the warm-up steps before the timer starts,
// or fewer on large grids to limit the cost of the serial reference.
inline int verify_steps(const int nx, const int ny, const int max_iters, const int warmups)
{
  const long long limit = (1LL << 27) / ((long long)nx * ny);
  return (int)std::min<long long>(std::min(warmups, max_iters) - 1, std::max(limit, 2LL));
}

// Look at the exponent bits in memory because fast-math drops NaN tests
static inline bool is_finite(const float *x)
{
  unsigned int bits;
  memcpy(&bits, x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// Serial double-precision reference, written as the separate accelerate, propagate,
// rebound and collision steps that the device kernel fuses.
//   init:      initial speeds, nine per cell
//   speeds:    device speeds after "steps" time steps
//   sum_u:     device sums of the velocity norms, "groups" values per time step
//   sum_cells: device counts of the fluid cells, "groups" values per time step
inline bool verify_d2q9(const int nx, const int ny, const int steps,
                        const float density, const float accel, const float omega,
                        const int *obstacles, const float *init,
                        const float *const speeds[9],
                        const float *sum_u, const int *sum_cells, const int groups)
{
  // Three to five times the rounding error of the single-precision kernel. The velocity
  // tolerance is in lattice units: rounding affects slow and fast flow equally.
  const double tol_speed = 4e-5; // relative to the density of the fluid
  const double tol_vel = 5e-7;
  const int ex[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
  const int ey[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
  const int opposite[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
  const double w[9] = {4.0/9, 1.0/9, 1.0/9, 1.0/9, 1.0/9, 1.0/36, 1.0/36, 1.0/36, 1.0/36};
  const double a1 = (double)density * accel / 9, a2 = (double)density * accel / 36;

  const size_t size = (size_t)nx * ny;
  std::vector<double> f(init, init + 9 * size), g(9 * size);
  double max_vel_err = 0, max_speed_err = 0;
  size_t mismatches = 0;

  for (int t = 0; t < steps; t++) {
    // accelerate the flow in the second row from the top
    for (int i = 0; i < nx; i++) {
      const size_t c = (size_t)(ny - 2) * nx + i;
      double *s = &f[9 * c];
      if (!obstacles[c] && s[3] - a1 > 0 && s[6] - a2 > 0 && s[7] - a2 > 0) {
        s[1] += a1; s[5] += a2; s[8] += a2;
        s[3] -= a1; s[6] -= a2; s[7] -= a2;
      }
    }

    double tot_u = 0;
    long long tot_cells = 0;
    for (int j = 0; j < ny; j++) {
      for (int i = 0; i < nx; i++) {
        const size_t c = (size_t)j * nx + i;
        double s[9];
        for (int k = 0; k < 9; k++) {
          const int x = (i - ex[k] + nx) % nx;
          const int y = (j - ey[k] + ny) % ny;
          s[k] = f[9 * ((size_t)y * nx + x) + k];
        }
        double *d = &g[9 * c];
        if (obstacles[c]) {
          for (int k = 0; k < 9; k++) d[k] = s[opposite[k]];
          continue;
        }
        double rho = 0, ux = 0, uy = 0;
        for (int k = 0; k < 9; k++) {
          rho += s[k];
          ux += ex[k] * s[k];
          uy += ey[k] * s[k];
        }
        ux /= rho;
        uy /= rho;
        for (int k = 0; k < 9; k++) {
          const double eu = ex[k] * ux + ey[k] * uy;
          const double equ = w[k] * rho * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy));
          d[k] = s[k] + omega * (equ - s[k]);
        }
        // the collision conserves the density and the momentum
        tot_u += std::sqrt(ux * ux + uy * uy);
        tot_cells++;
      }
    }
    f.swap(g);

    double dev_u = 0;
    long long dev_cells = 0;
    bool finite = true;
    for (int k = 0; k < groups; k++) {
      dev_u += sum_u[(size_t)t * groups + k];
      finite = finite && is_finite(&sum_u[(size_t)t * groups + k]);
      dev_cells += sum_cells[(size_t)t * groups + k];
    }
    const double err = std::fabs(dev_u - tot_u) / tot_cells;
    if (!finite || !(err <= tol_vel) || dev_cells != tot_cells || !(tot_u > 0)) mismatches++;
    max_vel_err = std::max(max_vel_err, err);
  }

  for (size_t c = 0; c < size; c++) {
    for (int k = 0; k < 9; k++) {
      const double err = std::fabs(speeds[k][c] - f[9 * c + k]) / density;
      if (!is_finite(&speeds[k][c]) || !(err <= tol_speed)) mismatches++;
      max_speed_err = std::max(max_speed_err, err);
    }
  }

  printf("Checked %d time steps: maximum error of the speeds = %e, of the average velocity = %e\n",
         steps, max_speed_err, max_vel_err);
  printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0;
}

#endif
