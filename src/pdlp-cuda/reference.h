// Verify a solution on the host from the original (unscaled) linear program.
// Only x and y are taken from the device. For feasible x and y, weak duality
// bounds the distance to the optimum by the gap. Here they are feasible within
// the tolerance, so the gap is an estimate of that distance and not a bound.

#ifndef REFERENCE_H
#define REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "cvar.h"

inline std::vector<double> reference_spmv(const csr_t& A, const std::vector<double>& x)
{
  std::vector<double> y(A.rows, 0.0);
  for (int i = 0; i < A.rows; i++)
    for (int k = A.offsets[i]; k < A.offsets[i + 1]; k++) y[i] += A.values[k] * x[A.indices[k]];
  return y;
}

// Return true when x and y satisfy the optimality conditions within tol
inline bool verify(const lp_t& lp, const std::vector<double>& x, const std::vector<double>& y,
                   const double tol)
{
  const std::vector<double> Ax = reference_spmv(lp.A, x);
  const std::vector<double> Aty = reference_spmv(lp.At, y);

  double primal_res = 0, dual_res = 0, bound_res = 0, primal_obj = 0, dual_obj = 0;
  double norm_b = 0, norm_c = 0;

  for (int i = 0; i < lp.A.rows; i++) {
    const double l = lp.con_lb[i], u = lp.con_ub[i];
    const double r = Ax[i] - std::max(l, std::min(Ax[i], u));
    primal_res += r * r;
    if (std::isfinite(l) && l != u) norm_b += l * l;
    if (std::isfinite(u)) norm_b += u * u;
    // y > 0 prices the lower bound and y < 0 the upper bound. A multiplier of
    // an infinite bound violates dual feasibility.
    const double b = y[i] > 0 ? l : u;
    if (std::isfinite(b)) dual_obj += y[i] * b;
    else dual_res += y[i] * y[i];
  }
  for (int j = 0; j < lp.A.cols; j++) {
    const double l = lp.var_lb[j], u = lp.var_ub[j];
    const double r = x[j] - std::max(l, std::min(x[j], u));
    bound_res += r * r;
    primal_obj += lp.c[j] * x[j];
    norm_c += lp.c[j] * lp.c[j];
    const double rc = lp.c[j] - Aty[j];  // reduced cost
    const double b = rc > 0 ? l : u;
    if (std::isfinite(b)) dual_obj += rc * b;
    else dual_res += rc * rc;
  }

  primal_res = std::sqrt(primal_res);
  dual_res = std::sqrt(dual_res);
  bound_res = std::sqrt(bound_res);
  const double gap = std::fabs(primal_obj - dual_obj);
  const double primal_tol = tol * (1 + std::sqrt(norm_b));
  const double dual_tol = tol * (1 + std::sqrt(norm_c));
  // The solver measures its gap with its own reduced costs, which differ from
  // those above by the dual residual. Hence the factor of two.
  const double solver_gap_tol = 2 * tol * (1 + std::fabs(primal_obj) + std::fabs(dual_obj));
  // The objective is far smaller than one, so the limit above is loose. Also limit
  // the gap relative to the objective: 5% when the tolerance is 1e-4.
  const double gap_tol = std::min(
    solver_gap_tol, 500 * tol * std::max(std::fabs(primal_obj), std::fabs(dual_obj)));

  printf("Host check: primal objective %.8e, dual objective %.8e\n", primal_obj, dual_obj);
  printf("  primal residual %.2e (limit %.2e)\n", primal_res, primal_tol);
  printf("  bound violation %.2e (limit %.2e)\n", bound_res, primal_tol);
  printf("  dual residual   %.2e (limit %.2e)\n", dual_res, dual_tol);
  printf("  gap             %.2e (limit %.2e)\n", gap, gap_tol);

  // False when a value is NaN
  return primal_res <= primal_tol && bound_res <= primal_tol && dual_res <= dual_tol &&
         gap <= gap_tol;
}

#endif
