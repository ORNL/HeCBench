// A double-precision host reference of the block-sparse Cholesky solve: a right-looking
// supernodal factorization over the panels of the plan (the same ordering and structure, none
// of the device's arithmetic), then the forward and backward substitutions.

// Include this header only once per translation unit.
#pragma once

// std::max.
#include <algorithm>
// std::sqrt, std::fabs, std::isfinite, INFINITY.
#include <cmath>
// printf.
#include <cstdio>
// std::vector for all dense/sparse arrays.
#include <vector>

// Provides SparseSystem, CholeskyPlan, HostPanelRowPosition, etc.
#include "utils.h"

// Solves A x = b with the factor structure of `plan`; returns false on a non-positive pivot.
inline bool reference(const SparseSystem &a, const CholeskyPlan &plan,
                      const std::vector<float> &assembled, std::vector<double> &x) {
  // Matrix dimension (number of unknowns).
  const int n = a.n;
  // Number of panels (supernodes) in the factorization plan.
  const size_t np = plan.panels.size();
  // Flat array of the row indices below each panel's diagonal block (indexed via rows_offset).
  const int *below_rows = plan.below_rows.data();
  // Working copy of the assembled panel storage, promoted to double; becomes the factor L.
  std::vector<double> l(assembled.begin(), assembled.end());
  // Maps each (permuted) column to the index of the panel that owns it.
  std::vector<int> col_panel(n);
  // Loop over all panels to fill col_panel.
  for (size_t p = 0; p < np; ++p) {
    // Reference to the current panel.
    const auto &panel = plan.panels[p];
    // Every column in this panel's column range belongs to panel p.
    for (int c = panel.col; c < panel.col + panel.width; ++c) col_panel[c] = static_cast<int>(p);
  }
  // Right-looking factorization: process panels in order.
  for (size_t p = 0; p < np; ++p) {
    // Reference to the current panel.
    const auto &panel = plan.panels[p];
    // w = number of columns in the panel, h = total rows (diagonal block + below rows).
    const int w = panel.width, h = panel.height;
    // Pointer to this panel's column-major storage.
    double *f = l.data() + panel.offset;  // f[c * h + r]
    // Dense Cholesky of the w x w diagonal block, also scaling the rows below it.
    for (int k = 0; k < w; ++k) {
      // Pivot (diagonal entry) for column k.
      const double d = f[k * h + k];
      // Matrix is not positive definite (or pivot is NaN): fail.
      if (!(d > 0.0)) return false;
      // Diagonal of L is the square root of the pivot.
      const double lkk = std::sqrt(d);
      // Store the diagonal entry of L.
      f[k * h + k] = lkk;
      // Scale the rest of column k (in-panel and below-panel rows) by 1 / L(k,k).
      for (int r = k + 1; r < h; ++r) f[k * h + r] /= lkk;
      // Update the remaining columns of the diagonal block with column k.
      for (int j = k + 1; j < w; ++j) {
        // L(j,k): the multiplier for column j.
        const double ljk = f[k * h + j];
        // Subtract L(r,k) * L(j,k) from rows r >= j of column j (lower triangle only).
        for (int r = j; r < h; ++r) f[j * h + r] -= f[k * h + r] * ljk;
      }
    }
    // The update -L_b L_b^T into the panels of the below rows (lower triangle).
    // Global row indices of this panel's below-diagonal rows.
    const int *rows = below_rows + panel.rows_offset;
    // bp: row position (within the panel) of the column of the update being formed.
    for (int bp = w; bp < h; ++bp) {
      // Global row/column index corresponding to panel row bp.
      const int rb = rows[bp - w];
      // Panel that owns column rb; the update lands in that panel.
      const auto &target = plan.panels[col_panel[rb]];
      // Pointer to column rb inside the target panel's storage.
      double *t = l.data() + target.offset + static_cast<int64_t>(rb - target.col) * target.height;
      // ap >= bp: row position of the entry in the lower triangle of the update.
      for (int ap = bp; ap < h; ++ap) {
        // Dot product of rows ap and bp of L_b over the panel's w columns.
        double s = 0.0;
        // Accumulate sum_k L(ap,k) * L(bp,k).
        for (int k = 0; k < w; ++k) s += f[k * h + ap] * f[k * h + bp];
        // Subtract the update from the target entry, located via its row position in the target.
        t[HostPanelRowPosition(target, below_rows, rows[ap - w])] -= s;
      }
    }
  }
  // Right-hand side after applying the fill-reducing permutation; becomes the solution.
  std::vector<double> y(n);
  // y = P b: gather rhs entries in permuted order.
  for (int i = 0; i < n; ++i) y[i] = a.rhs[plan.perm[i]];
  // Forward substitution L z = y, panel by panel in increasing order.
  for (size_t p = 0; p < np; ++p) {
    // Reference to the current panel.
    const auto &panel = plan.panels[p];
    // Panel width, height, and first column.
    const int w = panel.width, h = panel.height, col = panel.col;
    // Read-only pointer to this panel's factor storage.
    const double *f = l.data() + panel.offset;
    // Global row indices of the below-diagonal rows.
    const int *rows = below_rows + panel.rows_offset;
    // Process each column of the panel in order.
    for (int k = 0; k < w; ++k) {
      // Solve for the unknown of column k: divide by the diagonal.
      const double z = y[col + k] / f[k * h + k];
      // Store the result in place.
      y[col + k] = z;
      // Eliminate z from later rows: in-panel rows (r < w) are consecutive, others use `rows`.
      for (int r = k + 1; r < h; ++r) y[r < w ? col + r : rows[r - w]] -= f[k * h + r] * z;
    }
  }
  // Backward substitution L^T y = z, panels in decreasing order (q-- > 0 handles size_t).
  for (size_t q = np; q-- > 0;) {
    // Reference to the current panel.
    const auto &panel = plan.panels[q];
    // Panel width, height, and first column.
    const int w = panel.width, h = panel.height, col = panel.col;
    // Read-only pointer to this panel's factor storage.
    const double *f = l.data() + panel.offset;
    // Global row indices of the below-diagonal rows.
    const int *rows = below_rows + panel.rows_offset;
    // Process the panel's columns from last to first.
    for (int k = w - 1; k >= 0; --k) {
      // Start from the current value of the unknown.
      double s = y[col + k];
      // Subtract contributions of already-solved later unknowns (L^T row k = L column k).
      for (int r = k + 1; r < h; ++r) s -= f[k * h + r] * y[r < w ? col + r : rows[r - w]];
      // Divide by the diagonal to get the final value.
      y[col + k] = s / f[k * h + k];
    }
  }
  // Size the output vector to n entries.
  x.resize(n);
  // x = P^T y: scatter back to the original ordering.
  for (int i = 0; i < n; ++i) x[plan.perm[i]] = y[i];
  // Success: the factorization had all positive pivots.
  return true;
}

// ||A x - b|| / ||b|| in double precision.
// Templated on the element type of x (float for device results, double for the reference).
template <typename T>
double relative_residual(const SparseSystem &a, const std::vector<T> &x) {
  // rr = ||A x - b||^2, bb = ||b||^2 accumulators.
  double rr = 0.0, bb = 0.0;
  // Loop over the rows of A (CSR format).
  for (int i = 0; i < a.n; ++i) {
    // Dot product of row i of A with x.
    double s = 0.0;
    // Iterate over the nonzeros of row i.
    for (int e = a.row_offsets[i]; e < a.row_offsets[i + 1]; ++e) {
      // Accumulate A(i, col) * x(col) in double precision.
      s += static_cast<double>(a.values[e]) * static_cast<double>(x[a.col_ids[e]]);
    }
    // Residual of row i: (A x)_i - b_i.
    const double r = s - a.rhs[i];
    // Add to the squared residual norm.
    rr += r * r;
    // Add to the squared norm of b.
    bb += static_cast<double>(a.rhs[i]) * a.rhs[i];
  }
  // Relative 2-norm residual.
  return std::sqrt(rr / bb);
}

// The host reference must solve the original system A x = b (not only the factor it was given)
// before the device is compared against it; its residual is at the round-off of double precision.
inline bool verify_reference(const SparseSystem &a, const std::vector<double> &x_ref) {
  // Residual of the reference solution against the original system.
  const double residual = relative_residual(a, x_ref);
  // Report it.
  printf("Host reference: relative residual %.3e\n", residual);
  // Pass only if it is at double-precision round-off level.
  return residual < 1e-9;
}

// Checks a device solution against the host reference and the original system: all entries
// finite, the relative error in the max-norm and in the 2-norm, and the relative residual
// ||A x - b|| / ||b|| (float arithmetic: about 1e-6 for these systems).
inline bool verify_solution(const char *label, const SparseSystem &a, const std::vector<float> &x,
                            const std::vector<double> &x_ref) {
  // Max-norm and 2-norm accumulators for the difference and for the reference.
  double diff_max = 0.0, ref_max = 0.0, diff_2 = 0.0, ref_2 = 0.0;
  // Count of NaN/Inf entries in the device solution.
  size_t non_finite = 0;
  // Compare entry by entry.
  for (size_t i = 0; i < x_ref.size(); ++i) {
    // Skip (but count) entries that are NaN or infinite.
    if (!std::isfinite(x[i])) {
      // Record the bad entry.
      ++non_finite;
      // Do not let it pollute the norms.
      continue;
    }
    // Absolute difference from the reference.
    const double diff = std::fabs(x[i] - x_ref[i]);
    // Track the largest difference.
    diff_max = std::max(diff_max, diff);
    // Track the largest reference magnitude.
    ref_max = std::max(ref_max, std::fabs(x_ref[i]));
    // Sum of squared differences.
    diff_2 += diff * diff;
    // Sum of squared reference values.
    ref_2 += x_ref[i] * x_ref[i];
  }
  // Relative max-norm error (absolute if the reference is all zeros).
  const double error_max = ref_max > 0.0 ? diff_max / ref_max : diff_max;
  // Relative 2-norm error (absolute if the reference is all zeros).
  const double error_2 = ref_2 > 0.0 ? std::sqrt(diff_2 / ref_2) : std::sqrt(diff_2);
  // Residual against the original system; infinite if the solution has non-finite entries.
  const double residual = non_finite == 0 ? relative_residual(a, x) : INFINITY;
  // Print all metrics under the given label.
  printf("%s: relative error vs. reference %.3e (max-norm), %.3e (2-norm), relative residual "
         "%.3e, non-finite entries %zu\n",
         label, error_max, error_2, residual, non_finite);
  // Pass only if everything is finite and all three metrics are within tolerance.
  return non_finite == 0 && error_max < 1e-5 && error_2 < 1e-5 && residual < 1e-5;
}

// The kernels reset the backward-substitution accumulators and panel counters, and set the
// failure flag only on a non-positive or non-finite pivot; all three must be clean after the
// solves, or the next solve would start from stale state.
inline bool verify_clean_state(int failure, const std::vector<int> &counter,
                               const std::vector<float> &accumulator) {
  // Number of leftover nonzero counters / accumulators.
  size_t dirty_counters = 0, dirty_accumulators = 0;
  // Count panel counters that were not reset to zero.
  for (int c : counter) dirty_counters += c != 0;
  // Count accumulators that were not reset to zero.
  for (float v : accumulator) dirty_accumulators += v != 0.f;
  // Report the device state.
  printf("Device state after the solves: failure flag %d, stale panel counters %zu, stale "
         "accumulators %zu\n",
         failure, dirty_counters, dirty_accumulators);
  // Clean means: no failure and no stale counters or accumulators.
  return failure == 0 && dirty_counters == 0 && dirty_accumulators == 0;
}
