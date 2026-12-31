#ifndef AMGMK_REFERENCE_H
#define AMGMK_REFERENCE_H

#include <math.h>
#include <stdio.h>

// Check of one relaxation sweep that starts away from the solution u = 1.
//
// The kernel updates u in place, so its exact result depends on the order of
// the updates. The error e = 1 - u can still be bounded for any order. A sweep
// computes e_i = sum_j |a_ij| e_j / a_ii, where each e_j is an old or an already
// updated value. The initial error is a parabola in x,
//   e = c (ix + 1) (nx - ix),
// which vanishes just outside the grid, so (A e)_i >= 2c > 0 in every row and
// the error of every row decreases. As the weights are not negative, using
// updated neighbors can only decrease e_i further. Hence
//   Jacobi sweep from the initial u <= u_i <= 1,
// and a row which is not updated is below the lower bound.

static inline void relax_initial_guess(double *u, const int nx, const int ny, const int nz)
{
  const double c = 2.0 / ((nx + 1.0) * (nx + 1.0));  // error of at most 0.5
  for (int i = 0; i < nx * ny * nz; i++) {
    const int ix = i % nx;
    u[i] = 1.0 - c * (ix + 1) * (nx - ix);
  }
}

// u0: values before the sweep, u: values after the sweep
static inline bool relax_check_sweep(const double *A_data, const int *A_i, const int *A_j,
                                     const double *f, const double *u0, const double *u,
                                     const int n)
{
  const double tol = 1e-12;
  int errors = 0;
  for (int i = 0; i < n; i++) {
    double res = f[i];
    for (int jj = A_i[i] + 1; jj < A_i[i + 1]; jj++)
      res -= A_data[jj] * u0[A_j[jj]];
    const double jacobi = res / A_data[A_i[i]];

    // the bounds can only detect a skipped row if the sweep changes it
    if (!(jacobi - u0[i] > 1e-6) || !(u[i] >= jacobi - tol && u[i] <= 1.0 + tol)) {
      if (errors++ == 0)
        printf("Relax: row %d is %.15f, expected between %.15f and 1\n", i, u[i], jacobi);
    }
  }
  if (errors) printf("Relax: %d of %d rows are wrong after one sweep\n", errors, n);
  return errors == 0;
}

#endif
