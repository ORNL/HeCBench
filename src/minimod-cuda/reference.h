#ifndef MINIMOD_REFERENCE_H
#define MINIMOD_REFERENCE_H

// include after grid.h

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// The host reference solves a smaller problem than the default one. It is large
// enough for the wave to cross the inner region and most of the absorbing layer.
#define CHECK_GRID  100
#define CHECK_STEPS 300

// Serial double-precision solution compared with the wavefield u of the device
inline bool verify_wavefield(const struct grid_t &grid, const uint nsteps,
                             const llint sx, const llint sy, const llint sz,
                             const float *coefx, const float *coefy, const float *coefz,
                             const float *vp, const float *eta, const float *source,
                             const float *u)
{
  const double tol = 1e-4;  // relative to the largest value of the wavefield
  const llint dy = grid.ldimz, dx = grid.ldimz * grid.ldimy;
  const size_t size = grid.ldimx * grid.ldimy * grid.ldimz;
  std::vector<double> a(size, 0.0), b(size, 0.0), phi(size, 0.0);
  double *cur = a.data(), *next = b.data();
  const double c0 = (double)coefx[0] + coefy[0] + coefz[0];
  const double hx = 1.0 / (4.0 * grid.dx * grid.dx);
  const double hy = 1.0 / (4.0 * grid.dy * grid.dy);
  const double hz = 1.0 / (4.0 * grid.dz * grid.dz);

  for (uint n = 0; n < nsteps; n++) {
    for (llint i = 0; i < grid.nx; i++) {
      for (llint j = 0; j < grid.ny; j++) {
        for (llint k = 0; k < grid.nz; k++) {
          const llint c = IDX3_grid(i,j,k,grid);
          double lap = c0 * cur[c];
          for (int r = 1; r <= 4; r++)
            lap += coefx[r] * (cur[c+r*dx] + cur[c-r*dx]) +
                   coefy[r] * (cur[c+r*dy] + cur[c-r*dy]) +
                   coefz[r] * (cur[c+r] + cur[c-r]);
          if (i >= grid.x3 && i < grid.x4 && j >= grid.y3 && j < grid.y4 &&
              k >= grid.z3 && k < grid.z4) {
            next[c] = 2.0 * cur[c] - next[c] + vp[c] * lap;
          } else { // absorbing layer
            const double e = eta[c];
            next[c] = ((2.0 + 2.0*e - e*e) * cur[c] - next[c] +
                       vp[c] * (lap + phi[c])) / (1.0 + 2.0*e);
            phi[c] = (phi[c] -
              hx * ((double)eta[c+dx] - eta[c-dx]) * (cur[c+dx] - cur[c-dx]) -
              hy * ((double)eta[c+dy] - eta[c-dy]) * (cur[c+dy] - cur[c-dy]) -
              hz * ((double)eta[c+1] - eta[c-1]) * (cur[c+1] - cur[c-1])) / (1.0 + e);
          }
        }
      }
    }
    next[IDX3_grid(sx,sy,sz,grid)] += source[n];
    std::swap(cur, next);
  }

  double mag = 0, max_err = 0;
  bool ok = true;
  for (size_t c = 0; c < size; c++) mag = std::max(mag, std::fabs(cur[c]));
  if (!(mag > 0)) ok = false;
  for (llint i = 0; i < grid.nx; i++) {
    for (llint j = 0; j < grid.ny; j++) {
      for (llint k = 0; k < grid.nz; k++) {
        const llint c = IDX3_grid(i,j,k,grid);
        const double err = std::fabs(u[c] - cur[c]) / mag;
        max_err = std::max(max_err, err);
        if (!(err <= tol)) ok = false; // also catches NaN
      }
    }
  }
  printf("Maximum relative error after %u steps = %e\n", nsteps, max_err);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

#endif
