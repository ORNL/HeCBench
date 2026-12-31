/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The assembly kernels of the block Hessian assembler

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>
#include <algorithm>

#include "utils.h"

namespace cunls {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxCols = 8;  // the largest state (tangent size) of the generic kernel

/**
 * A factor's share J_f[:, a]ᵀ J_f[:, b] of a block pair (A, B) of H, a and b the factor's slots
 * of A and B; with the pair diagonal (A == B) and a == b, also J_f[:, a]ᵀ r_f of b.
 */
struct Contribution {
  int64_t jacobian;  // offset of J_f (row-major m x n) in the concatenated Jacobians
  int residual;      // offset of r_f in the concatenated residuals, -1: no share of b
  uint8_t m, n;      // residual and tangent dimension of the factor
  uint8_t p, q;      // first column of slot a and of slot b in J_f
};

/** Block pairs of one shape (rows x cols), diagonal or not, assembled by one launch. */
struct PairClass {
  int rows, cols;
  bool diagonal;
  int first, count;
};

/**
 * The gather lists of a factor graph, which depend on its structure only: per block pair of H
 * (a run of the pattern), the first column of state A, the run's offset in the rows of A and
 * its contributions; and the Jacobians and residuals of all batches, concatenated.
 */
struct GatherPlan {
  std::vector<PairClass> classes;
  std::vector<int> pair_col, pair_offset, pair_contrib;  // pair_contrib: npairs + 1 offsets
  std::vector<Contribution> contribs;
  std::vector<float> jacobians, residuals;
};

inline GatherPlan BuildGatherPlan(const FactorGraph &g, const HessianPattern &h) {
  struct Record {
    int a_col, b_col, offset;
    Contribution c;
  };
  GatherPlan plan;
  std::vector<Record> records;
  const int num_states = static_cast<int>(g.state_size.size());
  for (int s = 0; s < num_states; ++s) {
    if (g.state_col[s] < 0) continue;
    if (g.state_size[s] > kMaxCols) {
      fprintf(stderr, "A state of tangent size %d exceeds %d\n", g.state_size[s], kMaxCols);
      exit(1);
    }
    // Every free state has its diagonal pair, factors or not (an empty pair stores zeros).
    records.push_back({g.state_col[s], g.state_col[s], -1, {-1, -1, 0, 0, 0, 0}});
  }
  for (size_t bi = 0; bi < g.batches.size(); ++bi) {
    const ResidualBatch &b = g.batches[bi];
    if (b.tangent_dim > 255 || b.residual_dim > 255) {
      fprintf(stderr, "Batch %s: factors too large\n", b.name);
      exit(1);
    }
    const int64_t jacobian_base = static_cast<int64_t>(plan.jacobians.size());
    const int64_t residual_base = static_cast<int64_t>(plan.residuals.size());
    if (residual_base + b.residuals.size() > 0x7fffffff) {
      fprintf(stderr, "Too many residuals for a 32-bit offset\n");
      exit(1);
    }
    plan.jacobians.insert(plan.jacobians.end(), b.jacobians.begin(), b.jacobians.end());
    plan.residuals.insert(plan.residuals.end(), b.residuals.begin(), b.residuals.end());
    std::vector<int> slot_start(b.num_blocks, 0);
    for (int x = 1; x < b.num_blocks; ++x) slot_start[x] = slot_start[x - 1] + b.slot_sizes[x - 1];
    for (int f = 0; f < b.num_factors; ++f) {
      const int *st = b.states.data() + static_cast<size_t>(f) * b.num_blocks;
      for (int x = 0; x < b.num_blocks; ++x) {
        for (int y = 0; y < b.num_blocks; ++y) {
          const int cx = g.state_col[st[x]], cy = g.state_col[st[y]];
          if (cx < 0 || cy < 0) continue;  // a constant state: dropped
          Contribution c;
          c.jacobian = jacobian_base + static_cast<int64_t>(f) * b.residual_dim * b.tangent_dim;
          // A factor on one state twice: its cross terms belong to H only.
          c.residual = cx == cy && x == y ? static_cast<int>(residual_base) + f * b.residual_dim
                                          : -1;
          c.m = static_cast<uint8_t>(b.residual_dim);
          c.n = static_cast<uint8_t>(b.tangent_dim);
          c.p = static_cast<uint8_t>(slot_start[x]);
          c.q = static_cast<uint8_t>(slot_start[y]);
          const int offset =
              h.write_offsets[bi][(static_cast<size_t>(f) * b.num_blocks + x) * b.num_blocks + y];
          records.push_back({cx, cy, offset, c});
        }
      }
    }
  }
  std::vector<int> size_of_col(g.num_cols);
  for (int s = 0; s < num_states; ++s) {
    if (g.state_col[s] < 0) continue;
    for (int k = 0; k < g.state_size[s]; ++k) size_of_col[g.state_col[s] + k] = g.state_size[s];
  }
  // Grouped by class, then by pair in the order of the rows (stores close together).
  auto key = [&](const Record &r) {
    return std::make_tuple(size_of_col[r.a_col], size_of_col[r.b_col], r.a_col == r.b_col,
                           r.a_col, r.b_col, r.c.jacobian);
  };
  std::sort(records.begin(), records.end(),
            [&](const Record &x, const Record &y) { return key(x) < key(y); });
  for (size_t i = 0; i < records.size();) {
    const int pair = static_cast<int>(plan.pair_col.size());
    const int rows = size_of_col[records[i].a_col], cols = size_of_col[records[i].b_col];
    const bool diagonal = records[i].a_col == records[i].b_col;
    plan.pair_contrib.push_back(static_cast<int>(plan.contribs.size()));
    int offset = -1;
    size_t e = i;
    for (; e < records.size() && records[e].a_col == records[i].a_col &&
           records[e].b_col == records[i].b_col;
         ++e) {
      if (records[e].c.jacobian < 0) continue;
      if (offset >= 0 && records[e].offset != offset) {
        fprintf(stderr, "Inconsistent run offsets of a block pair\n");
        exit(1);
      }
      offset = records[e].offset;
      plan.contribs.push_back(records[e].c);
    }
    if (plan.classes.empty() || plan.classes.back().rows != rows ||
        plan.classes.back().cols != cols || plan.classes.back().diagonal != diagonal) {
      plan.classes.push_back({rows, cols, diagonal, pair, 0});
    }
    ++plan.classes.back().count;
    plan.pair_col.push_back(records[i].a_col);
    plan.pair_offset.push_back(std::max(offset, 0));  // a lone diagonal run: offset 0
    i = e;
  }
  plan.pair_contrib.push_back(static_cast<int>(plan.contribs.size()));
  return plan;
}

/**
 * The block pairs [first, first + count) of a class, one work-item per row i of a pair: the
 * sums over the pair's contributions of J_f[:, p + i]ᵀ J_f[:, q + j], j < cols, in registers
 * (the row's entry of J_f's slot a and its row of slot b loaded once per residual row), stored
 * once; with kDiagonal also b[col + i] = -sum J_f[:, p + i]ᵀ r_f. The rows of a pair are
 * consecutive work-items (the same contributions, through the cache).
 *
 * @tparam kBlockStorage Selects BSR addressing: the entry (i, j) of the pair sits in tile
 *         `row_offsets[col / b + i / b] + offset + j / b`, at `(i % b) * b + j % b`.
 * @tparam kCols         The pair's columns when known at compile time (0: `cols`, at most
 *                       kMaxCols).
 */
template <bool kBlockStorage, bool kDiagonal, int kCols>
void GatherHessian(int rows, int cols, int first, int count, int block_size,
                   const float *__restrict__ jacobians, const float *__restrict__ residuals,
                   const Contribution *__restrict__ contribs, const int *__restrict__ pair_col,
                   const int *__restrict__ pair_offset, const int *__restrict__ pair_contrib,
                   const int *__restrict__ row_offsets, float *__restrict__ hessian_values,
                   float *__restrict__ rhs) {
  constexpr int kN = kCols ? kCols : kMaxCols;
  const int total = count * rows;
  #pragma omp target teams distribute parallel for num_teams((total + kThreads - 1) / kThreads) \
      thread_limit(kThreads) \
      is_device_ptr(jacobians, residuals, contribs, pair_col, pair_offset, pair_contrib, \
                    row_offsets, hessian_values, rhs)
  for (int t = 0; t < total; t++) {
    const int pair = first + t / rows;
    const int i = t - (t / rows) * rows;
    const int n_cols = kCols ? kCols : cols;
    float acc[kN], b_acc = 0.f;
    #pragma unroll
    for (int j = 0; j < kN; j++) acc[j] = 0.f;
    const int end = pair_contrib[pair + 1];
    for (int c = pair_contrib[pair]; c < end; c++) {
      const Contribution x = contribs[c];
      const float *jf = jacobians + x.jacobian;
      for (int k = 0; k < x.m; k++) {
        const float *row = jf + k * x.n;
        const float a = row[x.p + i];
        float b[kN];
        #pragma unroll
        for (int j = 0; j < kN; j++) b[j] = j < n_cols ? row[x.q + j] : 0.f;
        #pragma unroll
        for (int j = 0; j < kN; j++) acc[j] = fmaf(a, b[j], acc[j]);
        if (kDiagonal && x.residual >= 0) b_acc = fmaf(a, residuals[x.residual + k], b_acc);
      }
    }
    const int col = pair_col[pair], offset = pair_offset[pair];
    if (kBlockStorage) {
      const int tile_row = row_offsets[col / block_size + i / block_size] + offset;
      float *dst = hessian_values + (i % block_size) * block_size;
      #pragma unroll
      for (int j = 0; j < kN; j++) {
        if (j < n_cols) {
          dst[static_cast<size_t>(tile_row + j / block_size) * block_size * block_size +
              j % block_size] = acc[j];
        }
      }
    } else {
      float *dst = hessian_values + row_offsets[col + i] + offset;
      #pragma unroll
      for (int j = 0; j < kN; j++) {
        if (j < n_cols) dst[j] = acc[j];
      }
    }
    if (kDiagonal) rhs[col + i] = -b_acc;
  }
}
}  // namespace
}  // namespace cunls
