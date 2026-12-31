#ifndef RBC_REFERENCE_H
#define RBC_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK_STEPS 10

// Starting temperature of the check: uniform random values in [0,1). In the
// first steps of the default problem, diffusion changes the temperature by less
// than the rounding error, so a wrong diffusion term would not be noticed.
// With this rough field advection and diffusion are both significant.
inline void check_temperature(const int size, float *T)
{
  unsigned int seed = 123;
  for (int i = 0; i < size; i++) {
    seed = 1664525u * seed + 1013904223u;
    T[i] = (seed >> 8) / 16777216.f;
  }
}

// Double-precision host version of the solver. The temperature has m rows
// (interior points in z) and n columns, as on the device.
class Reference {
public:
  Reference(const int m, const int n, const double ra, const float *T0)
    : m(m), n(n), dx(1.0 / (m + 1)), ra(ra), T(T0, T0 + (size_t)m * n),
      S((size_t)m * m), psi((size_t)m * n), w((size_t)m * n)
  {
    for (int k = 0; k < m; k++)
      for (int i = 0; i < m; i++)
        S[(size_t)k*m+i] = std::sqrt(2.0 / (m + 1)) *
                           std::sin((k + 1.0) * (i + 1.0) * M_PI / (m + 1));
  }

  // third-order Runge-Kutta steps with the time step limited by the velocity
  void run(const int steps, double dt) {
    std::vector<double> x(T.size()), y(T.size()), z(T.size()), tmp(T.size());
    for (int s = 0; s < steps; s++) {
      const double vmax = rhs(T, x);
      for (size_t i = 0; i < T.size(); i++) tmp[i] = T[i] + dt / 3 * x[i];
      rhs(tmp, y);
      for (size_t i = 0; i < T.size(); i++) tmp[i] = T[i] + 2 * dt / 3 * y[i];
      rhs(tmp, z);
      for (size_t i = 0; i < T.size(); i++) T[i] += dt / 4 * (x[i] + 3 * z[i]);
      dt = std::min(dx / vmax, dx * dx / 4);
    }
  }

  // Nusselt number at the top, as defined by NusseltCompute: a one-sided
  // difference of the deviation from the conductive profile 1-z
  double nusselt() const {
    double sum = 0;
    for (int j = 0; j < n; j++) {
      double d[3];
      for (int r = 0; r < 3; r++) d[r] = T[(size_t)(m-3+r)*n+j] - (3 - r) * dx;
      const double weight = (j == 0 || j == n-1) ? dx / 2 : dx;
      sum += weight * (-2.0/3 * d[0] + 3 * d[1] - 6 * d[2]) / (2 * dx);
    }
    return -sum / 2; // aspect ratio
  }

  const std::vector<double> &temperature() const { return T; }

private:
  const int m, n;
  const double dx, ra;
  std::vector<double> T, S, psi, w;

  // out = S * in, the sine transform in z
  void transform(const std::vector<double> &in, std::vector<double> &out) const {
    std::fill(out.begin(), out.end(), 0.0);
    for (int k = 0; k < m; k++) {
      double *o = &out[(size_t)k*n];
      for (int i = 0; i < m; i++) {
        const double s = S[(size_t)k*m+i];
        const double *p = &in[(size_t)i*n];
        for (int j = 0; j < n; j++) o[j] += s * p[j];
      }
    }
  }

  // Solve laplacian(laplacian(psi)) = -Ra dT/dx with psi = 0 and
  // laplacian(psi) = 0 on the walls. The device uses sine transforms in both
  // directions; here the x direction is solved as two tridiagonal systems.
  void stream(const std::vector<double> &f) {
    for (int i = 0; i < m; i++) {
      const double *p = &f[(size_t)i*n];
      double *r = &psi[(size_t)i*n];
      r[0] = r[n-1] = 0;
      for (int j = 1; j < n-1; j++) r[j] = -ra * dx*dx*dx*dx * (p[j+1] - p[j-1]) / (2 * dx);
    }
    transform(psi, w);
    std::vector<double> c(n);
    for (int k = 0; k < m; k++) {
      const double diag = 2 * std::cos((k + 1) * M_PI / (m + 1)) - 4;
      double *r = &w[(size_t)k*n];
      for (int twice = 0; twice < 2; twice++) {
        c[0] = 0;
        for (int j = 1; j < n-1; j++) {
          const double d = diag - c[j-1];
          c[j] = 1 / d;
          r[j] = (r[j] - r[j-1]) / d;
        }
        for (int j = n-3; j > 0; j--) r[j] -= c[j] * r[j+1];
      }
    }
    transform(w, psi);
  }

  // out = dT/dt; returns the largest velocity component
  double rhs(const std::vector<double> &f, std::vector<double> &out) {
    stream(f);
    double vmax = 0;
    for (int i = 0; i < m; i++) {
      for (int j = 0; j < n; j++) {
        const size_t c = (size_t)i*n + j;
        const double *q = &psi[c];
        // temperature 1 at the first wall and 0 at the other one
        const double zm = i > 0 ? f[c-n] : 1.0, zp = i < m-1 ? f[c+n] : 0.0;
        // no heat flux through the side walls
        const double xm = j > 0 ? f[c-1] : f[c+1], xp = j < n-1 ? f[c+1] : f[c-1];
        const double u = ((i < m-1 ? q[n] : 0.0) - (i > 0 ? q[-n] : 0.0)) / (2 * dx);
        double v;
        if (j == 0) v = 6 * q[1] - 3 * q[2] + 2.0/3 * q[3];
        else if (j == n-1) v = -6 * q[-1] + 3 * q[-2] - 2.0/3 * q[-3];
        else v = q[1] - q[-1];
        v /= -2 * dx;
        vmax = std::max(vmax, std::max(std::fabs(u), std::fabs(v)));
        out[c] = (xm + xp + zm + zp - 4 * f[c]) / (dx * dx) +
                 (u * (xp - xm) + v * (zp - zm)) / (2 * dx);
      }
    }
    return vmax;
  }
};

// Compare the device temperature and Nusselt number, CHECK_STEPS steps after
// check_temperature, with the host reference
inline bool verify_convection(const int m, const int n, const double ra,
                              const double dt, const float *T,
                              const float nusselt)
{
  const double tol_T = 1e-4, tol_nu = 5e-5;
  std::vector<float> T0((size_t)m * n);
  check_temperature(m * n, T0.data());
  Reference ref(m, n, ra, T0.data());
  ref.run(CHECK_STEPS, dt);
  const std::vector<double> &t = ref.temperature();
  const double nu = ref.nusselt();

  bool ok = true;
  double max_err = 0;
  for (size_t i = 0; i < t.size(); i++) {
    const double err = std::fabs(T[i] - t[i]);  // the temperature scale is 1
    max_err = std::max(max_err, err);
    if (!(err <= tol_T)) ok = false; // also catches NaN
  }
  const double err_nu = std::fabs(nusselt - nu) / std::fabs(nu);
  if (!(err_nu <= tol_nu)) ok = false;
  printf("Maximum temperature error after %d steps = %e\n", CHECK_STEPS, max_err);
  printf("Nusselt number = %f, reference = %f, relative error = %e\n", nusselt, nu, err_nu);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

#endif
