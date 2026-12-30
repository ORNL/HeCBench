#ifndef REFERENCE_H
#define REFERENCE_H

// Include this file after the simulation parameters and struct Particle

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Serial replay of the simulation on the host. Densities are accumulated in
// double precision, and the potential comes from a direct tridiagonal solver
// instead of the iterative solver of the benchmark.
struct Reference
{
  std::vector<Particle> ions, electrons;
  std::vector<double> ndi, nde, phi, ef;
  bool rewind_ok = true;

  // copy the initial state before the device changes it
  Reference(const Particle* ions_part, const Particle* electrons_part)
    : ions(ions_part, ions_part + NUM_IONS),
      electrons(electrons_part, electrons_part + NUM_ELECTRONS),
      ndi(NC + 1), nde(NC + 1), phi(NC + 1), ef(NC + 1) {}

  static void scatter(const std::vector<Particle> &part, std::vector<double> &den)
  {
    std::fill(den.begin(), den.end(), 0.0);
    for (const Particle &p : part)
      if (p.alive)
      {
        const double lc = p.x / DX;
        const int i     = (int)lc;
        den[i] += 1 - (lc - i);
        den[i + 1] += lc - i;
      }
    // particles per macroparticle and cell volume; half cells at the boundaries
    const double scale = PLASMA_DEN * (XL) / part.size() / DX;
    for (double &d : den) d *= scale;
    den[0] *= 2;
    den[NC] *= 2;
  }

  void field()
  {
    scatter(ions, ndi);
    scatter(electrons, nde);

    // -phi[i-1] + 2 phi[i] - phi[i+1] = dx^2 rho[i] / eps_0, phi = 0 at both ends
    std::vector<double> c(NC + 1, 0.0);
    phi[0] = phi[NC] = 0;
    for (int i = 1; i < NC; i++)
    {
      const double rhs = DX * DX * QE * (ndi[i] - nde[i]) / EPS_0;
      const double d   = 2 - c[i - 1];
      c[i]   = 1 / d;
      phi[i] = (rhs + phi[i - 1]) / d;
    }
    for (int i = NC - 1; i > 0; i--) phi[i] += c[i] * phi[i + 1];

    for (int i = 1; i < NC; i++) ef[i] = (phi[i - 1] - phi[i + 1]) / (2 * DX);
    ef[0]  = (phi[0] - phi[1]) / DX;
    ef[NC] = (phi[NC - 1] - phi[NC]) / DX;
  }

  static double field_at(double x, const double* ef)
  {
    const double lc = x / DX;
    const int i     = (int)lc;
    return ef[i] + (ef[i + 1] - ef[i]) * (lc - i);
  }

  // half a step back for the leapfrog scheme
  void rewind(std::vector<Particle> &part, double qm) const
  {
    for (Particle &p : part) p.v -= 0.5 * DT * qm * field_at(p.x, ef.data());
  }

  void push(std::vector<Particle> &part, double qm) const
  {
    for (Particle &p : part)
      if (p.alive)
      {
        p.v += DT * qm * field_at(p.x, ef.data());
        p.x += DT * p.v;
        p.alive = p.x >= X0 && p.x < XMAX;
      }
  }

  // The two species start at the same positions, so the initial field is only
  // rounding noise and an error in the rewound velocities does not show in the
  // final state. Compare them here, using the field of the benchmark.
  void check_rewind(const char* name, const std::vector<Particle> &part, double qm,
                    const Particle* result, const double* ef)
  {
    double err = 0, max_change = 0, vmax = 0;
    bool has_nan = false;
    for (size_t p = 0; p < part.size(); p++)
    {
      const double change = -0.5 * DT * qm * field_at(part[p].x, ef);
      const double d = std::fabs(result[p].v - part[p].v - change);
      if (std::isnan(d)) has_nan = true;
      err = std::max(err, d);
      max_change = std::max(max_change, std::fabs(change));
      vmax = std::max(vmax, std::fabs(part[p].v));
    }
    if (has_nan) err = NAN;
    printf("Rewind of the %s: largest velocity change %.3g, error %.3g\n", name, max_change, err);
    // the second term is the rounding error of the velocity
    if (!(err <= 1e-6 * max_change + 1e-15 * vmax)) rewind_ok = false;
  }

  void check_rewind(const Particle* ions_part, const Particle* electrons_part, const double* ef)
  {
    check_rewind("ions", ions, QE / (16 * AMU), ions_part, ef);
    check_rewind("electrons", electrons, -QE / ME, electrons_part, ef);
  }

  void run(int nsteps)
  {
    const double qm_i = QE / (16 * AMU), qm_e = -QE / ME;
    field();
    rewind(ions, qm_i);
    rewind(electrons, qm_e);
    for (int ts = 1; ts <= nsteps; ts++)
    {
      field();
      push(electrons, qm_e);
      push(ions, qm_i);
    }
  }
};

// Largest difference relative to the largest reference value
template <typename T>
static double field_error(const char* name, const T* result, const std::vector<double> &ref)
{
  double err = 0, norm = 0;
  bool has_nan = false;
  for (size_t i = 0; i < ref.size(); i++)
  {
    const double d = std::fabs(result[i] - ref[i]);
    if (std::isnan(d)) has_nan = true;
    err = std::max(err, d);
    norm = std::max(norm, std::fabs(ref[i]));
  }
  if (has_nan) err = NAN;
  printf("Relative error of %s: %.3g\n", name, err / norm);
  return err / norm;
}

// Number of particles with a different state: lost in only one of the two
// simulations, or with a different position (relative to the domain length) or
// velocity (relative to the largest velocity)
static int count_different(const char* name, const Particle* result,
                           const std::vector<Particle> &ref)
{
  double vmax = 0;
  for (const Particle &p : ref) vmax = std::max(vmax, std::fabs(p.v));
  int n = 0;
  for (size_t p = 0; p < ref.size(); p++)
    if (result[p].alive != ref[p].alive ||
        !(std::fabs(result[p].x - ref[p].x) <= 1e-5 * (XL)) ||
        !(std::fabs(result[p].v - ref[p].v) <= 1e-4 * vmax)) n++;
  printf("Number of different %s: %d of %zu\n", name, n, ref.size());
  return n;
}

// Repeat all time steps on the host and compare the final state
static bool verify(Reference &ref, const Particle* ions, const Particle* electrons,
                   const float* ndi, const float* nde, const double* phi, const double* ef)
{
  ref.run(NUM_TS);
  bool ok = ref.rewind_ok;
  // Rounding differs because the order of the atomic additions is not fixed, and
  // the potential of the iterative solver is only converged to about 1e-4. A few
  // of the 1e6 trajectories are sensitive to such small differences.
  ok &= field_error("ion density", ndi, ref.ndi) <= 1e-3;
  ok &= field_error("electron density", nde, ref.nde) <= 1e-3;
  ok &= field_error("potential", phi, ref.phi) <= 1e-3;
  ok &= field_error("electric field", ef, ref.ef) <= 1e-3;
  ok &= count_different("ions", ions, ref.ions) <= 20;
  ok &= count_different("electrons", electrons, ref.electrons) <= 20;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}
#endif
