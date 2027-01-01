/*
    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*/

/*----------------------------------------------------------------------------80
    Serial reference for the state vectors and Chebyshev moments.
    Include model.h, hamiltonian.h and vector.h of the version under test first.
------------------------------------------------------------------------------*/

#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// defined in sigma
void evolve(Model&, int, real, Hamiltonian&, Vector&);
void evolvex(Model&, int, real, Hamiltonian&, Vector&);
void find_moments_chebyshev(Model&, Hamiltonian&, Vector&, Vector&, Vector&);

struct ReferenceState
{
  std::vector<double> re, im;
  ReferenceState(int n) : re(n, 0.0), im(n, 0.0) {}
  void swap(ReferenceState& s) { re.swap(s.re), im.swap(s.im); }
  // this += (a + ib) * s
  void add(double a, double b, const ReferenceState& s)
  {
    for (size_t i = 0; i < re.size(); ++i) {
      re[i] += a * s.re[i] - b * s.im[i];
      im[i] += a * s.im[i] + b * s.re[i];
    }
  }
};

struct ReferenceHamiltonian
{
  int n, max_neighbor;
  double energy_max;
  std::vector<int> number, list;
  std::vector<double> potential, hopping_real, hopping_imag, xx;

  // copies the model because the Hamiltonian class takes over its arrays
  ReferenceHamiltonian(const Model& m)
    : n(m.number_of_atoms), max_neighbor(m.max_neighbor), energy_max(m.energy_max),
      number(m.neighbor_number, m.neighbor_number + n),
      list(m.neighbor_list, m.neighbor_list + m.number_of_pairs),
      potential(m.potential, m.potential + n),
      hopping_real(m.hopping_real, m.hopping_real + m.number_of_pairs),
      hopping_imag(m.hopping_imag, m.hopping_imag + m.number_of_pairs),
      xx(m.xx, m.xx + m.number_of_pairs)
  {}

  // Chebyshev recursion for T_m = T_m(H) |psi> and X_m = [X, T_m(H)] |psi>:
  // (t0, x0) = scale * H (t1, x1) + scale * ([X, H] t1 in x0) - (t0, x0)
  void step(
    double scale, ReferenceState& t0, const ReferenceState& t1, ReferenceState& x0,
    const ReferenceState& x1) const
  {
    scale /= energy_max;
    for (int i = 0; i < n; ++i) {
      double tr = potential[i] * t1.re[i], ti = potential[i] * t1.im[i];
      double xr = potential[i] * x1.re[i], xi = potential[i] * x1.im[i];
      for (int m = 0; m < number[i]; ++m) {
        const int k = i * max_neighbor + m;
        const int j = list[k];
        const double a = hopping_real[k], b = hopping_imag[k];
        const double hr = a * t1.re[j] - b * t1.im[j];
        const double hi = a * t1.im[j] + b * t1.re[j];
        tr += hr;
        ti += hi;
        xr += a * x1.re[j] - b * x1.im[j] - hr * xx[k];
        xi += a * x1.im[j] + b * x1.re[j] - hi * xx[k];
      }
      t0.re[i] = scale * tr - t0.re[i];
      t0.im[i] = scale * ti - t0.im[i];
      x0.re[i] = scale * xr - x0.re[i];
      x0.im[i] = scale * xi - x0.im[i];
    }
  }
};

// Look at the exponent bits in memory because fast-math drops NaN tests
static bool is_finite(const real* x)
{
  uint64_t bits = 0;
  memcpy(&bits, x, sizeof(real));
  return sizeof(real) == 8 ? ((bits >> 52) & 0x7ff) != 0x7ff : ((bits >> 23) & 0xff) != 0xff;
}

// Largest deviation relative to the largest reference magnitude
static bool compare(const char* name, Vector& result, const ReferenceState& ref)
{
  const size_t n = ref.re.size();
  const double tol = sizeof(real) == 8 ? 1e-12 : 1e-4;
  std::vector<real> re(n), im(n);
  result.copy_to_host(re.data(), im.data());

  double scale = 0, error = 0;
  bool finite = true;
  for (size_t i = 0; i < n; ++i) {
    scale = std::fmax(scale, std::fmax(std::fabs(ref.re[i]), std::fabs(ref.im[i])));
    error = std::fmax(error, std::fmax(std::fabs(re[i] - ref.re[i]), std::fabs(im[i] - ref.im[i])));
    finite = finite && is_finite(&re[i]) && is_finite(&im[i]);
  }
  const bool ok = finite && scale > 0 && error <= tol * scale;
  std::cout << "- " << name << ": relative error = ";
  if (finite && scale > 0)
    std::cout << error / scale;
  else
    std::cout << "invalid";
  std::cout << (ok ? "" : " (mismatch)") << std::endl;
  return ok;
}

// Compare the building blocks of the simulation, applied to a random state of
// the given model, with the serial reference
static bool verify(const std::string& input_dir)
{
  Model model(input_dir);
  model.number_of_moments = 20; // enough to run every kernel
  const int n = model.number_of_atoms;
  const double t =
    (model.number_of_steps_correlation > 0 ? model.time_step[0] : 0.2) * model.energy_max;

  ReferenceHamiltonian h(model);
  Hamiltonian H(model);

  Vector psi(n);
  model.initialize_state(psi, -1);
  ReferenceState t1(n);
  {
    std::vector<real> re(n), im(n);
    psi.copy_to_host(re.data(), im.data());
    t1.re.assign(re.begin(), re.end());
    t1.im.assign(im.begin(), im.end());
  }

  // reference
  ReferenceState left(t1), sz(t1), moments(model.number_of_moments);
  ReferenceState forward(n), backward(n), commutator(n);
  {
    // left = V |psi> + |psi>, where V = i [X, H]
    ReferenceState t0(n), x0(n), x1(n);
    h.step(1.0, t0, t1, x0, x1);
    left.add(0.0, h.energy_max, x0);
  }
  for (int i = 1; i < n; i += 2) {
    sz.re[i] = -sz.re[i];
    sz.im[i] = -sz.im[i];
  }
  {
    // U(+-t) = sum_m c_m (-+i)^m T_m(H), c_0 = J_0(t), c_m = 2 J_m(t)
    const int power_real[4] = {1, 0, -1, 0}, power_imag[4] = {0, -1, 0, 1};
    ReferenceState t0(n), x0(n), x1(n);
    for (int m = 0; m < model.number_of_moments || m < t || std::fabs(jn(m, t)) > 1e-16; ++m) {
      if (m < model.number_of_moments) {
        long double sum_real = 0, sum_imag = 0; // <left|T_m>, millions of terms
        for (int i = 0; i < n; ++i) {
          sum_real += left.re[i] * t1.re[i] + left.im[i] * t1.im[i];
          sum_imag += left.re[i] * t1.im[i] - left.im[i] * t1.re[i];
        }
        moments.re[m] = sum_real;
        moments.im[m] = sum_imag;
      }
      const double c = (m == 0 ? 1.0 : 2.0) * jn(m, t);
      forward.add(c * power_real[m % 4], c * power_imag[m % 4], t1);
      backward.add(c * power_real[m % 4], -c * power_imag[m % 4], t1);
      commutator.add(c * power_real[m % 4], c * power_imag[m % 4], x1);
      h.step(m == 0 ? 1.0 : 2.0, t0, t1, x0, x1);
      t0.swap(t1);
      x0.swap(x1);
    }
  }

  // device
  std::cout << "Verification against the serial reference" << std::endl;
  bool ok = true;
  Vector state(n), output(model.number_of_moments);
  H.apply_current(psi, state);
  state.add(psi);
  ok &= compare("current", state, left);
  find_moments_chebyshev(model, H, state, psi, output);
  ok &= compare("moments", output, moments);
  state.apply_sz(psi);
  ok &= compare("sigma_z", state, sz);
  state.copy(psi);
  evolve(model, 1, t, H, state);
  ok &= compare("U(+t)", state, forward);
  state.copy(psi);
  evolve(model, -1, t, H, state);
  ok &= compare("U(-t)", state, backward);
  state.copy(psi);
  evolvex(model, 1, t, H, state);
  ok &= compare("[X, U(+t)]", state, commutator);
  return ok;
}
