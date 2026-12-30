#ifndef CHE_REFERENCE_H
#define CHE_REFERENCE_H

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

// Serial Cahn-Hilliard steps with periodic boundaries, starting from c0.
// c, mu and f hold the device results after the given number of steps: c is the
// updated concentration, mu and f were computed from the previous one.
inline bool verify_che(const double *c0, const double *c, const double *mu, const double *f,
                       const int nx, const int ny, const int nz, const int steps,
                       const double dx, const double dy, const double dz, const double dt,
                       const double e_AA, const double e_BB, const double e_AB,
                       const double gamma, const double D)
{
  const size_t vol = (size_t)nx * ny * nz;
  std::vector<double> r_c(c0, c0 + vol), r_new(vol), r_mu(vol), r_f(vol);

  auto at = [=] (int x, int y, int z) {
    return ((size_t)((z + nz) % nz) * ny + (y + ny) % ny) * nx + (x + nx) % nx;
  };
  auto laplacian = [&] (const std::vector<double> &v, int x, int y, int z) {
    const double v2 = 2.0 * v[at(x,y,z)];
    return (v[at(x+1,y,z)] + v[at(x-1,y,z)] - v2) / (dx*dx) +
           (v[at(x,y+1,z)] + v[at(x,y-1,z)] - v2) / (dy*dy) +
           (v[at(x,y,z+1)] + v[at(x,y,z-1)] - v2) / (dz*dz);
  };

  for (int t = 0; t < steps; t++) {
    for (int z = 0; z < nz; z++)
      for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
          const size_t i = at(x,y,z);
          const double v = r_c[i];
          r_mu[i] = 4.5 * ((v + 1.0) * e_AA + (v - 1.0) * e_BB - 2.0 * v * e_AB) +
                    3.0 * v + v * v * v - gamma * laplacian(r_c, x, y, z);
          const double gx = (r_c[at(x+1,y,z)] - r_c[at(x-1,y,z)]) / (2.0*dx);
          const double gy = (r_c[at(x,y+1,z)] - r_c[at(x,y-1,z)]) / (2.0*dy);
          const double gz = (r_c[at(x,y,z+1)] - r_c[at(x,y,z-1)]) / (2.0*dz);
          r_f[i] = 2.25 * ((v + 1.0) * (v + 1.0) * e_AA + (v - 1.0) * (v - 1.0) * e_BB +
                           2.0 * (1.0 - v * v) * e_AB) +
                   1.5 * v * v + 0.25 * v * v * v * v +
                   0.5 * gamma * (gx * gx + gy * gy + gz * gz);
        }
    for (int z = 0; z < nz; z++)
      for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++)
          r_new[at(x,y,z)] = r_c[at(x,y,z)] + dt * D * laplacian(r_mu, x, y, z);
    std::swap(r_c, r_new);
  }

  const double tol = 1e-13; // absolute, the values are of order one
  double err_c = 0.0, err_mu = 0.0, err_f = 0.0;
  size_t mismatches = 0;
  for (size_t i = 0; i < vol; i++) {
    const double ec = std::fabs(c[i] - r_c[i]);
    const double em = std::fabs(mu[i] - r_mu[i]);
    const double ef = std::fabs(f[i] - r_f[i]);
    err_c = std::fmax(err_c, ec);
    err_mu = std::fmax(err_mu, em);
    err_f = std::fmax(err_f, ef);
    // the negated comparisons also catch NaN
    if (!(ec <= tol) || !(em <= tol) || !(ef <= tol)) mismatches++;
  }

  printf("Maximum error after %d steps: c %e, mu %e, f %e\n", steps, err_c, err_mu, err_f);
  printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0;
}

#endif
