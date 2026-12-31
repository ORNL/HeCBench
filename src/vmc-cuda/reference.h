#ifndef REFERENCE_H
#define REFERENCE_H

#include <cmath>
#include <cstdio>
#include <random>

// Exact expectation values for psi = (1 + r12/2) exp(-2(r1 + r2)).
// With s = r1 + r2, t = r1 - r2, u = r12 the volume element is proportional to
// (s*s - t*t) u ds dt du for |t| <= u <= s. The integral over t and u of
// s^p u^k exp(-4s) leaves a gamma function in s.
static double hylleraas_integral(int k, int p) {
  const double c = 2.0 / (k + 3) - 2.0 / (3.0 * (k + 5));
  return c * std::tgamma(k + p + 6.0) / std::pow(4.0, k + p + 6);
}

// moment of the density psi^2 = (1 + u + u^2/4) exp(-4s)
static double density_moment(int k, int p) {
  return hylleraas_integral(k, p) + hylleraas_integral(k + 1, p) +
         0.25 * hylleraas_integral(k + 2, p);
}

// Acceptance ratio of the Metropolis walk (uniform steps in [-1, 1] for each
// coordinate), sampled on the host with a different generator in double precision
static double reference_acceptance() {
  const int nstep = 20000000, nequil = 10000;
  std::mt19937_64 gen(2024);
  auto uniform = [&gen]() { return (gen() >> 11) * 0x1.0p-53; };
  double x[6] = {0.5, 0, 0, -0.5, 0, 0};
  double p = 0;
  long naccept = 0;
  for (int step = -nequil; step < nstep; step++) {
    double y[6];
    for (int i = 0; i < 6; i++) y[i] = x[i] + (uniform() - 0.5) * 2.0;
    const double r1 = std::sqrt(y[0]*y[0] + y[1]*y[1] + y[2]*y[2]);
    const double r2 = std::sqrt(y[3]*y[3] + y[4]*y[4] + y[5]*y[5]);
    const double dx = y[0] - y[3], dy = y[1] - y[4], dz = y[2] - y[5];
    const double r12 = std::sqrt(dx*dx + dy*dy + dz*dz);
    const double pnew = (1 + 0.5 * r12) * std::exp(-2 * (r1 + r2));
    if (pnew * pnew > p * p * uniform()) {
      p = pnew;
      for (int i = 0; i < 6; i++) x[i] = y[i];
      if (step >= 0) naccept++;
    }
  }
  return (double)naccept / nstep;
}

// Compare the averages over nsample blocks with the reference values.
static bool verify(int nsample, double r1, double r2, double r12, double accept) {
  const double norm = density_moment(0, 0);
  const double r1_ref = 0.5 * density_moment(0, 1) / norm; // <r1> = <r2> = <s>/2
  const double r12_ref = density_moment(1, 0) / norm;
  const double accept_ref = reference_acceptance();

  // The first term covers the bias of the generator (all walkers use the same
  // LCG sequence) and of single precision. The second term is five times the
  // standard deviation of a block average (about 2e-4).
  const double tol = 3e-4 + 1e-3 / std::sqrt((double)nsample);
  // dominated by the statistical error of the reference
  const double accept_tol = 2e-3;

  printf(" reference: <r1> = <r2> = %.6f  <r12> = %.6f  acceptance ratio=%.2f%%\n",
         r1_ref, r12_ref, 100.0 * accept_ref);

  // the comparisons are false for NaN
  const bool ok = std::fabs(r1 - r1_ref) <= tol &&
                  std::fabs(r2 - r1_ref) <= tol &&
                  std::fabs(r12 - r12_ref) <= tol &&
                  std::fabs(accept - accept_ref) <= accept_tol;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

#endif
