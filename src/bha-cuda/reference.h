// Host references and checks of the Hessian assembly.
//
//  - reference(): per factor H_f = J_f^T J_f and b_f = -J_f^T r_f in double precision, scattered
//    by searching each entry's column in the pattern (independent of the write offsets the
//    device kernel uses), with per entry the sum of the magnitudes of its terms.
//  - verify(): the device result against it, entry by entry.
//  - validate_host(): checks of the host side the device relies on (the scatter maps and the
//    reference itself).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "utils.h"

// H and b in double precision, and per entry the sum of the magnitudes of the terms added to it
// (the scale of its float round-off; zero for an entry no factor touches) and their number.
struct Reference {
  std::vector<double> values, rhs;
  std::vector<double> values_scale, rhs_scale;
  std::vector<uint32_t> values_terms, rhs_terms;
};

// Returns the number of contributions whose entry is not in the pattern (zero if complete).
inline size_t reference(const FactorGraph &g, const HessianPattern &h, Reference &ref) {
  const int u = h.unit;
  ref.values.assign(h.num_values, 0.0);
  ref.values_scale.assign(h.num_values, 0.0);
  ref.values_terms.assign(h.num_values, 0);
  ref.rhs.assign(g.num_cols, 0.0);
  ref.rhs_scale.assign(g.num_cols, 0.0);
  ref.rhs_terms.assign(g.num_cols, 0);
  size_t missing = 0;
  // The index of the value of (row, col), or -1 if the pattern has no such tile.
  auto entry = [&](int row, int col) -> int64_t {
    const int *begin = h.col_ids.data() + h.row_offsets[row / u];
    const int *end = h.col_ids.data() + h.row_offsets[row / u + 1];
    const int *tile = std::lower_bound(begin, end, col / u);
    if (tile == end || *tile != col / u) return -1;
    return static_cast<int64_t>(tile - h.col_ids.data()) * u * u + (row % u) * u + col % u;
  };
  for (const auto &b : g.batches) {
    const int m = b.residual_dim, n = b.tangent_dim;
    std::vector<int> col(n);
    for (int f = 0; f < b.num_factors; ++f) {
      const int *st = b.states.data() + static_cast<size_t>(f) * b.num_blocks;
      for (int s = 0, p = 0; s < b.num_blocks; ++s) {
        for (int k = 0; k < b.slot_sizes[s]; ++k, ++p) {
          col[p] = g.state_col[st[s]] < 0 ? -1 : g.state_col[st[s]] + k;
        }
      }
      const float *j = b.jacobians.data() + static_cast<size_t>(f) * m * n;
      const float *r = b.residuals.data() + static_cast<size_t>(f) * m;
      for (int p = 0; p < n; ++p) {
        if (col[p] < 0) continue;
        double acc = 0.0, magnitude = 0.0;
        for (int k = 0; k < m; ++k) {
          const double term = static_cast<double>(j[k * n + p]) * r[k];
          acc += term;
          magnitude += std::abs(term);
        }
        ref.rhs[col[p]] -= acc;
        ref.rhs_scale[col[p]] += magnitude;
        ref.rhs_terms[col[p]] += m;
        for (int q = 0; q < n; ++q) {
          if (col[q] < 0) continue;
          double hpq = 0.0;
          magnitude = 0.0;
          for (int k = 0; k < m; ++k) {
            const double term = static_cast<double>(j[k * n + p]) * j[k * n + q];
            hpq += term;
            magnitude += std::abs(term);
          }
          const int64_t index = entry(col[p], col[q]);
          if (index < 0) {
            ++missing;
            continue;
          }
          ref.values[index] += hpq;
          ref.values_scale[index] += magnitude;
          ref.values_terms[index] += m;
        }
      }
    }
  }
  return missing;
}

// The device sums the terms of an entry in float: the residual rows of a factor by fma, the
// factors by atomic adds in no fixed order. Rounding errors of N terms add up like a random
// walk, to about u * sqrt(N) of the sum of the term magnitudes (u = 2^-24, the float unit
// round-off), N * u at the very worst. An entry may be off by up to `kAllowedUnits` times the
// typical amount; the bound grows with the number of factors that share the entry, so heavily
// shared entries are judged as fairly as private ones.
constexpr double kUnitRoundoff = 5.9604644775390625e-8;  // 2^-24
constexpr double kAllowedUnits = 4.0;

struct ArrayCheck {
  double max_error = 0.0;   // max |a - ref| / (sum of the magnitudes of the terms)
  double utilization = 0.0; // max |a - ref| / the allowed error; the check needs <= 1
  size_t stray = 0;         // untouched entries (no terms) that are not exactly 0
  size_t non_finite = 0;
  bool ok() const { return utilization <= 1.0 && stray == 0 && non_finite == 0; }
};

inline ArrayCheck check_array(const std::vector<float> &a, const std::vector<double> &ref,
                              const std::vector<double> &scale,
                              const std::vector<uint32_t> &terms) {
  ArrayCheck c;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(a[i])) {
      ++c.non_finite;
    } else if (scale[i] == 0.0) {
      c.stray += a[i] != 0.f;
    } else {
      const double error = std::abs(a[i] - ref[i]);
      c.max_error = std::max(c.max_error, error / scale[i]);
      c.utilization = std::max(
          c.utilization, error / (kAllowedUnits * kUnitRoundoff * std::sqrt(terms[i]) * scale[i]));
    }
  }
  return c;
}

// Compares the device H and b of one storage layout with the host reference, entry by entry
// (see kAllowedUnits); no entry may be non-finite, and the entries no factor touches must be
// exactly zero (a misdirected scatter fails one of these).
inline bool verify(const char *label, const std::vector<float> &values,
                   const std::vector<float> &rhs, const Reference &ref) {
  const ArrayCheck h = check_array(values, ref.values, ref.values_scale, ref.values_terms);
  const ArrayCheck b = check_array(rhs, ref.rhs, ref.rhs_scale, ref.rhs_terms);
  printf("%s check: Hessian max error %.3e (%.2f of the allowed, stray %zu, non-finite %zu), rhs "
         "max error %.3e (%.2f of the allowed, stray %zu, non-finite %zu)\n",
         label, h.max_error, h.utilization, h.stray, h.non_finite, b.max_error, b.utilization,
         b.stray, b.non_finite);
  return h.ok() && b.ok();
}

// ---------------------------------------------------------------------------------------------
// Host-side validation
// ---------------------------------------------------------------------------------------------

// The pattern is sorted and in range, and the maps the kernel scatters with (the factors'
// columns, the block-pair write offsets and the per-column tables) address, for every pair of
// free columns of every factor, exactly the entry the pattern holds for that (row, column).
inline size_t count_scatter_map_errors(const FactorGraph &g, const HessianPattern &h) {
  const int u = h.unit;
  const int rows = g.num_cols / u;
  if (h.row_offsets.size() != static_cast<size_t>(rows) + 1 ||
      h.num_values != h.col_ids.size() * u * u) {
    return 1;
  }
  size_t errors = 0;
  for (int r = 0; r < rows; ++r) {
    for (int e = h.row_offsets[r]; e < h.row_offsets[r + 1]; ++e) {
      const bool in_range = h.col_ids[e] >= 0 && h.col_ids[e] < rows;
      errors += !in_range || (e > h.row_offsets[r] && h.col_ids[e] <= h.col_ids[e - 1]);
    }
  }
  for (size_t i = 0; i < g.batches.size(); ++i) {
    const ResidualBatch &b = g.batches[i];
    const BatchTables t = BuildTables(b, u);
    const int n = b.tangent_dim, nb = b.num_blocks;
    for (int f = 0; f < b.num_factors; ++f) {
      const int *cols = h.factor_cols[i].data() + static_cast<size_t>(f) * nb;
      const int *offsets = h.write_offsets[i].data() + static_cast<size_t>(f) * nb * nb;
      for (int p = 0; p < n; ++p) {
        const int bp = t.block_of_col[p];
        if (cols[bp] < 0) continue;
        // The row of column p (a row of tiles for u > 1), and the in-tile row.
        const int row = cols[bp] / u + (u > 1 ? t.tile_of_col[p] : t.offset_in_block[p]);
        if (u > 1 && t.sub_of_col[p] != (cols[bp] + t.offset_in_block[p]) % u) ++errors;
        for (int q = 0; q < n; ++q) {
          const int bq = t.block_of_col[q];
          if (cols[bq] < 0) continue;
          const int col = cols[bq] / u + (u > 1 ? t.tile_of_col[q] : t.offset_in_block[q]);
          const int tile = h.row_offsets[row] + offsets[bp * nb + bq] +
                           (u > 1 ? t.tile_of_col[q] : t.offset_in_block[q]);
          const bool found = tile >= h.row_offsets[row] && tile < h.row_offsets[row + 1] &&
                             h.col_ids[tile] == col;
          errors += !found;
        }
      }
    }
  }
  return errors;
}

// The reference against a dense one on a small problem: the same sums accumulated per residual
// row into a dense matrix, so that the pattern can be checked too (every nonzero of the dense
// H inside it, every entry of it equal to the dense one).
inline bool validate_reference(int unit) {
  const FactorGraph g = MakeBundleAdjustment(12, 20, 3, 7);
  const HessianPattern h = BuildPattern(g, unit);
  Reference ref;
  const size_t missing = reference(g, h, ref);
  const int n = g.num_cols;
  std::vector<double> dense(static_cast<size_t>(n) * n, 0.0), dense_rhs(n, 0.0);
  for (const auto &b : g.batches) {
    const int m = b.residual_dim, t = b.tangent_dim;
    for (int f = 0; f < b.num_factors; ++f) {
      const int *st = b.states.data() + static_cast<size_t>(f) * b.num_blocks;
      std::vector<int> col;
      for (int s = 0; s < b.num_blocks; ++s) {
        for (int k = 0; k < b.slot_sizes[s]; ++k) {
          col.push_back(g.state_col[st[s]] < 0 ? -1 : g.state_col[st[s]] + k);
        }
      }
      const float *j = b.jacobians.data() + static_cast<size_t>(f) * m * t;
      const float *r = b.residuals.data() + static_cast<size_t>(f) * m;
      for (int k = 0; k < m; ++k) {
        for (int p = 0; p < t; ++p) {
          if (col[p] < 0) continue;
          dense_rhs[col[p]] -= static_cast<double>(j[k * t + p]) * r[k];
          for (int q = 0; q < t; ++q) {
            if (col[q] >= 0) {
              dense[static_cast<size_t>(col[p]) * n + col[q]] +=
                  static_cast<double>(j[k * t + p]) * j[k * t + q];
            }
          }
        }
      }
    }
  }
  size_t errors = missing;
  auto close = [](double a, double b) { return std::abs(a - b) <= 1e-12 * (1.0 + std::abs(b)); };
  for (int row = 0; row < n; ++row) {
    errors += !close(ref.rhs[row], dense_rhs[row]);
    const int *begin = h.col_ids.data() + h.row_offsets[row / unit];
    const int *end = h.col_ids.data() + h.row_offsets[row / unit + 1];
    for (int col = 0; col < n; ++col) {
      const double expected = dense[static_cast<size_t>(row) * n + col];
      const int *tile = std::lower_bound(begin, end, col / unit);
      if (tile == end || *tile != col / unit) {
        errors += expected != 0.0;  // a nonzero outside the pattern
      } else {
        const size_t index =
            static_cast<size_t>(tile - h.col_ids.data()) * unit * unit + (row % unit) * unit +
            col % unit;
        errors += !close(ref.values[index], expected);
      }
    }
  }
  return errors == 0;
}

// Validates the host data the device results are judged by, before any device result is.
inline bool validate_host(const FactorGraph &g, const HessianPattern &csr,
                          const HessianPattern &bsr) {
  const bool reference_ok = validate_reference(csr.unit) && validate_reference(bsr.unit);
  const size_t csr_errors = count_scatter_map_errors(g, csr);
  const size_t bsr_errors = count_scatter_map_errors(g, bsr);
  printf("Host checks: reference vs. dense %s, scatter map errors: CSR %zu, BSR %zu\n",
         reference_ok ? "ok" : "MISMATCH", csr_errors, bsr_errors);
  return reference_ok && csr_errors == 0 && bsr_errors == 0;
}
