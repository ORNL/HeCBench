#ifndef CFD_REFERENCE_H
#define CFD_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// number of time steps compared with the host reference
#define CHECK_STEPS 20

// flux of the five conserved variables u through the face normal n
inline void reference_flux(const double *u, const double *n, double *f,
                           double &p, double &wave_speed)
{
  const double gamma = 1.4f;
  const double v[3] = {u[1] / u[0], u[2] / u[0], u[3] / u[0]};
  const double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
  const double vn = v[0]*n[0] + v[1]*n[1] + v[2]*n[2];
  p = (gamma - 1.0) * (u[4] - 0.5 * u[0] * v2);
  wave_speed = std::sqrt(v2) + std::sqrt(gamma * p / u[0]);
  f[0] = u[0] * vn;
  for (int d = 0; d < 3; d++) f[1+d] = u[1+d] * vn + p * n[d];
  f[4] = (u[4] + p) * vn;
}

// Serial double-precision solution after CHECK_STEPS steps from the far-field
// state ff, compared with the device result. The arrays have the device layout,
// with a stride of nelr; only the nel cells of the input mesh are compared.
inline bool verify_euler(const int nel, const int nelr, const float *areas,
                         const int *neighbors, const float *normals,
                         const float *ff, const float *variables)
{
  const int nvar = 5, nnb = 4;
  const double tol = 2e-5;  // relative to the largest value of each variable
  const double ffd[nvar] = {ff[0], ff[1], ff[2], ff[3], ff[4]};
  std::vector<double> u((size_t)nel * nvar), old, flux(u.size()), step(nel);
  for (size_t i = 0; i < u.size(); i++) u[i] = ffd[i % nvar];

  for (int s = 0; s < CHECK_STEPS; s++) {
    old = u;
    for (int i = 0; i < nel; i++) {
      const double zero[3] = {0, 0, 0};
      double f[nvar], p, c;
      reference_flux(&u[(size_t)i*nvar], zero, f, p, c);
      step[i] = 0.5 / (std::sqrt((double)areas[i]) * c);
    }
    for (int rk = 0; rk < 3; rk++) {
      for (int i = 0; i < nel; i++) {
        const double *ui = &u[(size_t)i*nvar];
        double *r = &flux[(size_t)i*nvar];
        for (int v = 0; v < nvar; v++) r[v] = 0;
        for (int j = 0; j < nnb; j++) {
          const int nb = neighbors[i + j*nelr];
          double n[3], fi[nvar], fn[nvar], pi, pn, ci, cn;
          for (int d = 0; d < 3; d++) n[d] = normals[i + (j + d*nnb)*nelr];
          reference_flux(ui, n, fi, pi, ci);
          if (nb >= 0) {          // interior face with artificial viscosity
            const double *un = &u[(size_t)nb*nvar];
            reference_flux(un, n, fn, pn, cn);
            const double len = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
            for (int v = 0; v < nvar; v++)
              r[v] += 0.5 * (fi[v] + fn[v]) - 0.1 * len * (ci + cn) * (ui[v] - un[v]);
          } else if (nb == -1) {  // wing
            for (int d = 0; d < 3; d++) r[1+d] += n[d] * pi;
          } else {                // far field
            reference_flux(ffd, n, fn, pn, cn);
            for (int v = 0; v < nvar; v++) r[v] += 0.5 * (fi[v] + fn[v]);
          }
        }
      }
      for (int i = 0; i < nel; i++)
        for (int v = 0; v < nvar; v++)
          u[(size_t)i*nvar+v] = old[(size_t)i*nvar+v] + step[i] / (3 - rk + 1) * flux[(size_t)i*nvar+v];
    }
  }

  bool ok = nel > 0;
  double max_err = 0;
  for (int v = 0; v < nvar; v++) {
    double mag = 0;
    for (int i = 0; i < nel; i++) mag = std::max(mag, std::fabs(u[(size_t)i*nvar+v]));
    if (!(mag > 0)) ok = false;
    for (int i = 0; i < nel; i++) {
      const double err = std::fabs(variables[i + v*nelr] - u[(size_t)i*nvar+v]) / mag;
      max_err = std::max(max_err, err);
      if (!(err <= tol)) ok = false; // also catches NaN
    }
  }
  printf("Maximum relative error after %d steps = %e\n", CHECK_STEPS, max_err);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

#endif
