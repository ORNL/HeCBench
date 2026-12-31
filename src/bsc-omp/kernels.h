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

// The numeric kernels of the block-sparse Cholesky solver, in OpenMP target offload: the
// kernels of ../bsc-cuda/kernels.h with the same names, arguments, tiling and arithmetic.
//
//  - __syncwarp() is a barrier of the whole team (OpenMP has no narrower one), so the code a
//    barrier sits in runs on every thread of the team: FactorKernel's 32-thread diagonal block
//    step takes it with the other threads idle, and the loops of the warp kernels that hold one
//    run to the bound of the widest panel of the team.
//  - Shuffles and votes (WarpTriangularSolve, the warp kernels, BackwardKernel's reduction) go
//    through team-private arrays; the triangular solve publishes x_k by its owner thread and
//    takes one barrier per column (TeamTriangularSolveT).
//  - BackwardKernel: the CUDA kernel adds the sums of the CTAs of a panel up in `accumulator`
//    and the last CTA, found by `counter`, solves; that needs a device-scope fence, which
//    OpenMP offers neither portably nor on nvc++ (no `flush` in target regions, `seq_cst`
//    ignored). One team takes a panel's task with row_begin 0 and sums all of its tiles
//    instead; `accumulator` and `counter` stay zero (the checks of main.cpp still hold).
//  - No programmatic dependent launch (AwaitPredecessor/StartSuccessor): every target region
//    completes before the next starts. 1 / sqrtf(pivot) replaces rsqrt.approx (inline PTX), and
//    the float4 shared-memory loads are scalar. Kernels take Args by pointer to device memory,
//    not by value (OpenMP has no kernel parameter space; a firstprivate copy is per team).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

#include "block_sparse_cholesky_analysis.h"

#ifndef WARPS_PER_TEAM
#define WARPS_PER_TEAM 4
#endif

namespace cunls {
namespace {

#pragma omp declare target

constexpr int kThreads = 256;
constexpr int kW = 64;          // internal::kCholeskyPanelWidth
constexpr int kR = 64;          // internal::kCholeskyTileRows
constexpr int kPad = kW + 1;    // shared-memory row stride: conflict-free column access
constexpr int kRows = kW + kR;  // stacked rows of FactorKernel, plus y_pᵀ
constexpr int kB = 16;          // column block of FactorKernel

/// Small panels (or runs) per team of the warp kernels, 32 threads each.
constexpr int kWarpsPerTeam = WARPS_PER_TEAM;

/**
 * A pivot within this fraction of its original diagonal entry (either sign)
 * is a rank deficiency, not a failure: about 100 float epsilons, the
 * round-off floor of a pivot whose diagonal entry is cancelled by the
 * updates (free gauges land near 1e-6). Its unknown is fixed at zero (a zero
 * column with a zero reciprocal), which solves a consistent semidefinite
 * system along a free gauge (Gauss-Newton without an anchored state).
 * Regular pivots can be far below their diagonal entries (strongly coupled
 * states, e.g. motion priors: 1e-4), so the threshold stays tight.
 */
constexpr float kZeroPivot = 1e-5f;

#pragma omp end declare target

static_assert(kW == internal::kCholeskyPanelWidth && kR == internal::kCholeskyTileRows,
              "the kernels are written for the plan's panel width and tile rows");
static_assert(internal::kCholeskySmallPanelRows == 32, "the warp kernels hold a row per lane");

using Panel = internal::CholeskyPlan::Panel;
using Run = internal::CholeskyPlan::Run;
using Task = internal::CholeskyPlan::Task;
using Launch = internal::CholeskyPlan::Launch;
using Phase = internal::CholeskyPlan::Phase;

/**
 * The device arrays of the numeric phase, read or written by its kernels: one struct, so every
 * kernel takes (Args, its tasks, their count) and the solve launches them from one place.
 */
struct Args {
  const Panel *panels;    ///< The plan's panels.
  const int *below_rows;  ///< Below rows of all panels.
  const Run *runs;        ///< Update runs of all panels.
  const int *relmap;      ///< Target positions of the runs' rows.
  const int *perm;        ///< Permuted column -> original column.
  const int *row_active;  ///< SetRowActivity(), or null for all rows.
  const float *original;  ///< Per column of an updated panel: A's diagonal entry.
  float *factor;          ///< The panels of L.
  float *diagonal;        ///< The panels' L_D (column-major, reciprocals on the diagonal).
  float *y;               ///< Permuted right-hand side, reduced by the forward substitution.
  float *x;               ///< Per column z = L^{-1} b, then the solution.
  float *accumulator;     ///< Backward substitution: L_bᵀ x per column (zero between solves).
  int *counter;           ///< Backward substitution: finished teams per panel (zero between).
  int *failure;           ///< Set by a non-positive or non-finite pivot (or a short team).
};

#pragma omp declare target

/** Sets the failure flag: 1 for a non-positive or non-finite pivot, 2 for a short team. */
inline void SetFailure(int *failure, int code = 1) {
  #pragma omp atomic write
  *failure = code;
}

/** An atomic add of `v`; a subtraction is an add of the negation (it lowers to a CAS loop). */
inline void AtomicAdd(float *p, float v) {
  #pragma omp atomic update
  *p += v;
}

/**
 * Whether any column of a panel is a needed row (SparseLinearSolver::SetRowActivity; always
 * without row activity). Every thread checks the columns itself rather than voting with its
 * team: a barrier under a branch the compiler cannot prove uniform can make it run the team in
 * generic mode (a warp short, and every register taken).
 */
inline bool PanelActive(bool valid, const Panel &panel, const Args &args) {
  if (!valid || args.row_active == nullptr) return valid;
  for (int i = 0; i < panel.width; ++i) {
    if (args.row_active[args.perm[panel.col + i]] != 0) return true;
  }
  return false;
}

/** Loads the column-major w x w L_D of a panel into ld[row][column] (whole team). */
inline void LoadDiagonal(const float *d, int w, float (*ld)[kPad], int t) {
  const int i = t % kW, c0 = t / kW;
  float v[kW * kW / kThreads];
  #pragma unroll
  for (int m = 0; m < kW * kW / kThreads; ++m) {
    const int c = c0 + m * (kThreads / kW);
    v[m] = i < w && c < w ? d[c * w + i] : 0.f;
  }
  #pragma unroll
  for (int m = 0; m < kW * kW / kThreads; ++m) ld[i][c0 + m * (kThreads / kW)] = v[m];
}

/**
 * The team: v := L_D^{-T} v, v (w <= kW entries) in team-private memory; ld holds L_D with the
 * reciprocals of its diagonal on the diagonal. Thread i keeps v_i; x_k is final once the
 * updates of x_{k+1}.. reached it, so its owner publishes it in v[k] and one barrier per column
 * lets the threads below take it. Ends with a barrier.
 */
inline void TeamTriangularSolveT(const float (*ld)[kPad], int w, float *v, int t) {
  float own = t < w ? v[t] : 0.f;
  #pragma omp barrier
  for (int k = w - 1; k >= 0; --k) {
    if (t == k) v[k] = own * ld[k][k];
    #pragma omp barrier
    if (t < k) own -= ld[k][t] * v[k];
  }
}

#pragma omp end declare target

/**
 * out[i] = in[perm[i]]; with `diagonal_slot`, also original[i] = the diagonal entry of A at
 * permuted column i, read from the assembled factor (factor[diagonal_slot[i]], 0 without one)
 * before the factorization updates it.
 */
inline void PermuteKernel(int n, const int *perm, const float *in, float *out,
                          const int64_t *diagonal_slot, const float *factor, float *original) {
  #pragma omp target teams distribute parallel for thread_limit(kThreads) \
      is_device_ptr(perm, in, out, diagonal_slot, factor, original)
  for (int i = 0; i < n; i++) {
    out[i] = in[perm[i]];
    if (diagonal_slot != nullptr) {
      const int64_t d = diagonal_slot[i];
      original[i] = d >= 0 ? factor[d] : 0.f;
    }
  }
}

/** out[perm[i]] = in[i]. */
inline void UnpermuteKernel(int n, const int *perm, const float *in, float *out) {
  #pragma omp target teams distribute parallel for thread_limit(kThreads) \
      is_device_ptr(perm, in, out)
  for (int i = 0; i < n; i++) out[perm[i]] = in[i];
}

/**
 * One team per (panel, 64 below rows) of a level: factors the stacked panel
 * [D; B; y_pᵀ] (D the diagonal block, B the team's rows below it, y_p the
 * panel's part of the forward-substitution vector): L_D = chol(D), B L_D^{-T}
 * and, as the last row, z_pᵀ = y_pᵀ L_D^{-T} (the forward substitution of the
 * panel comes out of the row solve). Then y[rows of B] -= (B L_D^{-T}) z_p.
 * Every team of a panel factors D redundantly; the one with row_begin 0
 * stores L_D (column-major, in `diagonal`, reciprocals on its diagonal) and z_p,
 * each stores its rows of B L_D^{-T} in place. y_p is final: the panels
 * below finished in earlier levels. A root (no rows below) instead solves
 * L_Dᵀ x_p = z_p right away and stores x_p: it has no backward task.
 *
 * Blocked by 16 columns: the first 32 threads factor the 16 x 16 diagonal block in
 * groups of 4 columns (a thread per row), a thread per row solves the rows below it, and
 * the trailing columns take the rank-16 update, 3 x 8 outputs per thread
 * with the 16 multipliers of its columns in registers. The upper triangle of
 * D takes garbage that is never read.
 */
inline void FactorKernel(const Args *d_args, const Task *tasks, int count) {
  #pragma omp target teams num_teams(count) thread_limit(kThreads) \
      is_device_ptr(d_args, tasks)
  {
    float tile[kRows + 1][kPad];
    float reciprocal[kW];  // 1 / L_D(k, k)
    float corner[4][4];    // the 4 x 4 diagonal block of a column group
    float group[4][kB];    // the 4 columns of a column group
    float limit[kW];       // zero-pivot limits (kZeroPivot)
    float partial[kThreads / kR][kR];
    #pragma omp parallel num_threads(kThreads)
    {
      const Args &args = *d_args;
      const int t = omp_get_thread_num(), lane = t % 32;
      if (t == 0 && omp_get_num_threads() != kThreads) SetFailure(args.failure, 2);
      for (int item = omp_get_team_num(); item < count; item += omp_get_num_teams()) {
        const Task task = tasks[item];
        const Panel panel_info = args.panels[task.index];
        const int col = panel_info.col, w = panel_info.width, h = panel_info.height;
        const bool root = h == w;
        const int below = std::max(0, std::min(kR, h - w - task.row_begin));
        const int rows = w + below + 1;  // y_pᵀ last
        float *panel = args.factor + panel_info.offset;
        if (!PanelActive(true, panel_info, args)) {
          // An idle panel is not factored; a root gets its zero solution here.
          if (root && t < w) args.x[col + t] = 0.f;
        } else {
          {
            // Threads along rows (coalesced), all loads in flight before the stores.
            const int i = t % kRows, j0 = t / kRows;
            const float *src = panel + (i < w ? i : task.row_begin + i);
            float v[kW / 2];
            #pragma unroll
            for (int m = 0; m < kW / 2; ++m) {
              const int j = j0 + 2 * m;
              v[m] = i < rows - 1 && j < w ? src[j * h] : 0.f;
            }
            if (i < rows - 1) {
              #pragma unroll
              for (int m = 0; m < kW / 2; ++m) tile[i][j0 + 2 * m] = v[m];
            }
          }
          if (t < w) tile[rows - 1][t] = args.y[col + t];
          if (t < kW) {
            // A's diagonal: in the panel itself while no update has reached it (a leaf).
            const float a_tt =
                t >= w ? 0.f : panel_info.leaf ? panel[t * h + t] : args.original[col + t];
            limit[t] = kZeroPivot * a_tt;
          }
          #pragma omp barrier
          for (int kb = 0; kb < w; kb += kB) {
            const int bw = std::min(kB, w - kb);
            // 16 x 16 diagonal block: thread i < 32 holds row kb + i.
            float r[kB], lim[kB], xv[4];
            if (t < 32) {
              #pragma unroll
              for (int c = 0; c < kB; ++c) {
                r[c] = lane < bw && c <= lane ? tile[kb + lane][kb + c] : 0.f;
                lim[c] = limit[kb + c];
              }
            }
            // Groups of 4 columns, two round trips through team memory each: the owner
            // threads publish the group's 4 x 4 diagonal block, every thread factors it in
            // registers and solves its own row against it, then the 4 columns are published
            // and every row takes the rank-4 update. Thread c keeps the reciprocal and the
            // failure of column c (written after the loop).
            float own_scale = 0.f;
            bool own_failure = false;
            #pragma unroll
            for (int c0 = 0; c0 < kB; c0 += 4) {
              if (c0 < bw) {
                if (t < 32 && lane >= c0 && lane < c0 + 4) {
                  #pragma unroll
                  for (int b = 0; b < 4; ++b) corner[lane - c0][b] = r[c0 + b];
                }
                #pragma omp barrier
                if (t < 32) {
                  float a[4][4];
                  #pragma unroll
                  for (int x = 0; x < 4; ++x) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) a[x][b] = corner[x][b];
                  }
                  // The group's block: L (lower), scales 1 / L(b, b); a vanishing
                  // pivot (rank deficiency) fixes its unknown: zero scale.
                  float lg[4][4], scale[4];
                  #pragma unroll
                  for (int b = 0; b < 4; ++b) {
                    float pivot = a[b][b];
                    #pragma unroll
                    for (int q = 0; q < b; ++q) pivot -= lg[b][q] * lg[b][q];
                    // Only a finite pivot can be a rank deficiency; an infinite one fails below.
                    const bool zero = std::isfinite(pivot) && fabsf(pivot) <= lim[c0 + b];
                    scale[b] = zero ? 0.f : 1.f / sqrtf(pivot);
                    const bool own = lane == c0 + b;
                    own_scale = own ? scale[b] : own_scale;
                    own_failure |= own && !zero && (!(pivot > 0.f) || !std::isfinite(pivot));
                    #pragma unroll
                    for (int x = b + 1; x < 4; ++x) {
                      float v = a[x][b];
                      #pragma unroll
                      for (int q = 0; q < b; ++q) v -= lg[x][q] * lg[b][q];
                      lg[x][b] = v * scale[b];
                    }
                  }
                  // The thread's own row of the group's columns (zero above the diagonal).
                  #pragma unroll
                  for (int b = 0; b < 4; ++b) {
                    float v = r[c0 + b];
                    #pragma unroll
                    for (int q = 0; q < b; ++q) v -= xv[q] * lg[b][q];
                    xv[b] = lane >= c0 + b ? v * scale[b] : 0.f;
                  }
                  if (lane < kB) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) group[b][lane] = xv[b];
                  }
                }
                #pragma omp barrier
                if (t < 32) {
                  #pragma unroll
                  for (int b = 0; b < 4; ++b) {
                    #pragma unroll
                    for (int j = c0 + 4; j < kB; ++j) r[j] -= xv[b] * group[b][j];
                    if (lane >= c0 + b) r[c0 + b] = xv[b];
                  }
                }
              }
            }
            if (t < 32) {
              if (lane < bw) reciprocal[kb + lane] = own_scale;
              if (own_failure) SetFailure(args.failure);
              if (lane < bw) {
                #pragma unroll
                for (int c = 0; c < kB; ++c) {
                  if (c <= lane) tile[kb + lane][kb + c] = r[c];
                }
              }
            }
            #pragma omp barrier
            // Rows below the block: x L_blockᵀ = row, one thread per row.
            const int first = kb + bw;
            if (t < rows - first) {
              const int i = first + t;
              float x[kB];
              #pragma unroll
              for (int c = 0; c < kB; ++c) {
                if (c < bw) {
                  float acc0 = tile[i][kb + c], acc1 = 0.f;  // two chains
                  #pragma unroll
                  for (int j = 0; j + 1 < c; j += 2) {
                    acc0 -= x[j] * tile[kb + c][kb + j];
                    acc1 -= x[j + 1] * tile[kb + c][kb + j + 1];
                  }
                  if (c % 2 == 1) acc0 -= x[c - 1] * tile[kb + c][kb + c - 1];
                  x[c] = (acc0 + acc1) * reciprocal[kb + c];
                  tile[i][kb + c] = x[c];
                }
              }
            }
            #pragma omp barrier
            // Trailing update of columns first..w-1, rows first..rows-1.
            if (first < w) {
              const int jj = t % 16, ii = t / 16;
              float lj[3][kB];
              #pragma unroll
              for (int q = 0; q < 3; ++q) {
                const int j = first + jj + 16 * q;
                #pragma unroll
                for (int c = 0; c < kB; ++c) lj[q][c] = j < w && c < bw ? tile[j][kb + c] : 0.f;
              }
              #pragma unroll
              for (int m = 0; m < 8; ++m) {
                const int i = first + ii + 16 * m;
                if (i < rows) {
                  float li[kB];
                  #pragma unroll
                  for (int c = 0; c < kB; ++c) li[c] = tile[i][kb + c];
                  #pragma unroll
                  for (int q = 0; q < 3; ++q) {
                    const int j = first + jj + 16 * q;
                    float acc = 0.f;
                    #pragma unroll
                    for (int c = 0; c < kB; ++c) acc += li[c] * lj[q][c];
                    if (j < w) tile[i][j] -= acc;
                  }
                }
              }
            }
            #pragma omp barrier
          }
          float *zp = tile[rows - 1];
          if (root) {
            // Nothing below the panel: its backward step L_Dᵀ x_p = z_p needs nothing from
            // other panels, so it is taken here (L_D with the reciprocals on its diagonal).
            if (t < w) tile[t][t] = reciprocal[t];
            TeamTriangularSolveT(tile, w, zp, t);
            if (t < w) args.x[col + t] = zp[t];
          } else {
            if (task.row_begin == 0) {
              if (t < w) args.x[col + t] = zp[t];
              // L_D, column-major.
              float *d = args.diagonal + panel_info.diagonal_offset;
              const int i = t % kW;
              #pragma unroll 4
              for (int c = t / kW; c < w; c += kThreads / kW) {
                if (i < w) d[c * w + i] = i > c ? tile[i][c] : i == c ? reciprocal[c] : 0.f;
              }
            }
            if (below > 0) {
              const int r = t % kR, q = t / kR;
              float *dst = panel + w + task.row_begin + r;
              float acc = 0.f;
              #pragma unroll 4
              for (int c = q; c < w; c += kThreads / kR) {
                if (r < below) {
                  const float v = tile[w + r][c];
                  dst[c * h] = v;
                  acc += v * zp[c];
                }
              }
              partial[q][r] = acc;
              #pragma omp barrier
              if (t < below) {
                float sum = 0.f;
                #pragma unroll
                for (int s = 0; s < kThreads / kR; ++s) sum += partial[s][t];
                AtomicAdd(args.y + args.below_rows[panel_info.rows_offset + task.row_begin + t],
                          -sum);
              }
            }
          }
        }
        #pragma omp barrier
      }
    }
  }
}

/**
 * One team per (run, 64 rows): the update -L_b[rows] L_b[run]ᵀ of a panel
 * into the target panel of the run (rows at or below the run, columns of the
 * run), lower triangle of the target's diagonal block only. Each thread
 * computes 4 x 4 outputs (rows 4 tx.., columns 4 ty..), a warp the same 8 columns,
 * so the warps past the run's columns (a short run) skip the product; the tile then
 * goes through team memory so the reductions into the target run along its rows
 * (coalesced). Reductions (atomic adds), which also let two sources of a
 * level update one target; with one source per target the result is exact
 * and deterministic all the same.
 */
inline void UpdateKernel(const Args *d_args, const Task *tasks, int count) {
  #pragma omp target teams num_teams(count) thread_limit(kThreads) \
      is_device_ptr(d_args, tasks)
  {
    alignas(16) float as[kW][kR];
    alignas(16) float bs[kW][kR];
    #pragma omp parallel num_threads(kThreads)
    {
      const Args &args = *d_args;
      constexpr int kWarps = kThreads / 32;
      const int t = omp_get_thread_num(), lane = t % 32, warp = t / 32;
      if (t == 0 && omp_get_num_threads() != kThreads) SetFailure(args.failure, 2);
      for (int item = omp_get_team_num(); item < count; item += omp_get_num_teams()) {
        const Task task = tasks[item];
        const Run run = args.runs[task.index];
        const Panel source = args.panels[run.source];
        // An idle source updates only panels of its own (idle) subproblem.
        if (PanelActive(true, source, args)) {
          const int w = source.width, h = source.height;
          const int rows = std::min(kR, h - w - task.row_begin), cols = run.end - run.begin;
          const float *src = args.factor + source.offset + w;
          // Target positions (relative map): of the lane's rows, and of the warp's columns.
          const Panel target = args.panels[run.target];
          const int *rel = args.relmap + run.relmap_offset + task.row_begin - run.begin;
          int row_pos[kR / 32], col_pos[kW / kWarps];
          #pragma unroll
          for (int half = 0; half < kR / 32; ++half) {
            const int i = lane + 32 * half;
            row_pos[half] = i < rows ? rel[i] : -1;
          }
          #pragma unroll
          for (int c = 0; c < kW / kWarps; ++c) {
            const int j = warp + kWarps * c;
            col_pos[c] = j < cols ? args.relmap[run.relmap_offset + j] : 0;
          }
          {
            const int i = t % kR, k0 = t / kR;
            float va[kW * kR / kThreads], vb[kW * kR / kThreads];
            #pragma unroll
            for (int m = 0; m < kW * kR / kThreads; ++m) {
              const int k = k0 + m * (kThreads / kR);
              va[m] = i < rows && k < w ? src[k * h + task.row_begin + i] : 0.f;
              vb[m] = i < cols && k < w ? src[k * h + run.begin + i] : 0.f;
            }
            #pragma unroll
            for (int m = 0; m < kW * kR / kThreads; ++m) {
              as[k0 + m * (kThreads / kR)][i] = va[m];
              bs[k0 + m * (kThreads / kR)][i] = vb[m];
            }
          }
          #pragma omp barrier
          const int tx = t % 16, ty = t / 16;
          float acc[4][4] = {};
          const int k_end = 8 * (t / 32) < cols ? w : 0;  // the same for the whole warp
          for (int k = 0; k < k_end; ++k) {
            const float *a = &as[k][4 * tx];
            const float *b = &bs[k][4 * ty];
            const float av[4] = {a[0], a[1], a[2], a[3]}, bv[4] = {b[0], b[1], b[2], b[3]};
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              #pragma unroll
              for (int n = 0; n < 4; ++n) acc[m][n] += av[m] * bv[n];
            }
          }
          #pragma omp barrier
          // as := the tile, column-major (as[j][i]).
          #pragma unroll
          for (int n = 0; n < 4; ++n) {
            float *dst = &as[4 * ty + n][4 * tx];
            dst[0] = acc[0][n];
            dst[1] = acc[1][n];
            dst[2] = acc[2][n];
            dst[3] = acc[3][n];
          }
          #pragma omp barrier
          float *dst = args.factor + target.offset;
          #pragma unroll
          for (int c = 0; c < kW / kWarps; ++c) {
            const int j = warp + kWarps * c;
            if (j >= cols) break;  // the whole warp
            float *column = dst + static_cast<int64_t>(col_pos[c]) * target.height;
            #pragma unroll
            for (int half = 0; half < kR / 32; ++half) {
              if (row_pos[half] >= col_pos[c]) {
                AtomicAdd(column + row_pos[half], -as[j][lane + 32 * half]);
              }
            }
          }
        }
        #pragma omp barrier
      }
    }
  }
}

/**
 * Backward substitution, one team per panel of a level (levels in reverse; a root was solved
 * by its factor task): the team sums L_b[rows]ᵀ x[rows] over all the panel's below rows, tile
 * by tile in registers, then solves x_p = L_D^{-T} (z_p - sum). The plan has a task per
 * (panel, 64 below rows); the one with row_begin 0 takes the whole panel and the others
 * return. (The CUDA version spreads a tall panel over its tiles' CTAs, which add their sums up
 * in `accumulator` and hand the solve to the last one; that needs a device-scope fence, which
 * OpenMP offers only as a flush, and not every compiler supports a flush in a target region.
 * `accumulator` and `counter` stay zero.)
 */
inline void BackwardKernel(const Args *d_args, const Task *tasks, int count) {
  #pragma omp target teams num_teams(count) thread_limit(kThreads) \
      is_device_ptr(d_args, tasks)
  {
    float ld[kW][kPad];
    float products[kW][kR + 1];  // per column k, per row r of a tile: the sum of L_b(r, k) x[r]
    float v[kW];                 // z_p - L_b[rows]ᵀ x[rows], then the panel's solution
    #pragma omp parallel num_threads(kThreads)
    {
      const Args &args = *d_args;
      const int t = omp_get_thread_num();
      if (t == 0 && omp_get_num_threads() != kThreads) SetFailure(args.failure, 2);
      for (int item = omp_get_team_num(); item < count; item += omp_get_num_teams()) {
        const Task task = tasks[item];
        if (task.row_begin == 0) {
          const Panel panel = args.panels[task.index];
          const int col = panel.col, w = panel.width, h = panel.height;
          float *x = args.x;
          if (!PanelActive(true, panel, args)) {
            // Idle panel (not factored): a zero solution, so nothing stale is read.
            if (t < w) x[col + t] = 0.f;
          } else {
            LoadDiagonal(args.diagonal + panel.diagonal_offset, w, ld, t);
            constexpr int kPerThread = kW / (kThreads / kR);
            const int r = t % kR, q = t / kR;
            float acc[kPerThread] = {};
            for (int row_begin = 0; row_begin < h - w; row_begin += kR) {
              const int below = std::min(kR, h - w - row_begin);
              const float *l = args.factor + panel.offset + w + row_begin;
              const int row = r < below ? args.below_rows[panel.rows_offset + row_begin + r] : -1;
              float lr[kPerThread];
              #pragma unroll
              for (int m = 0; m < kPerThread; ++m) {
                const int k = q + m * (kThreads / kR);
                lr[m] = r < below && k < w ? l[k * h + r] : 0.f;
              }
              const float xr = row >= 0 ? x[row] : 0.f;
              #pragma unroll
              for (int m = 0; m < kPerThread; ++m) acc[m] += lr[m] * xr;
            }
            #pragma unroll
            for (int m = 0; m < kPerThread; ++m) products[q + m * (kThreads / kR)][r] = acc[m];
            #pragma omp barrier
            if (t < w) {
              const int rows = std::min(kR, h - w);
              float s[4] = {0.f, 0.f, 0.f, 0.f};
              int i = 0;
              for (; i + 3 < rows; i += 4) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) s[u] += products[t][i + u];
              }
              for (; i < rows; ++i) s[0] += products[t][i];
              v[t] = x[col + t] - ((s[0] + s[1]) + (s[2] + s[3]));
            }
            TeamTriangularSolveT(ld, w, v, t);
            if (t < w) x[col + t] = v[t];
          }
        }
        #pragma omp barrier
      }
    }
  }
}

#pragma omp declare target

/**
 * Factors one small panel of at most W columns with a warp of 32 threads (the warp version of
 * FactorKernel); every thread of the team calls it, `wmax` the widest panel of the team. Lane i
 * holds row i of the stacked panel [D; B] (diagonal block, then the rows below it) from the
 * current column on, shifted down after every column, so the column loop stays rolled. Column j
 * takes its pivot and the multipliers L(j + l, j) from the column the lanes published in
 * `column` (double-buffered: one barrier per column), then every row takes the rank-1 update.
 * The lanes of the diagonal-block rows also hold the panel's part y_p of the forward
 * substitution and update it like a column: z_j = y_j / L(j, j), y_i -= L(i, j) z_j. The
 * zero-pivot test compares against A's diagonal: from `original`, or from the panel itself for
 * a leaf (no update reached it).
 *
 * A panel with rows below stores each column's results as soon as they are final: its
 * column of L_D (column-major for small panels, one coalesced store; the reciprocal on the
 * diagonal), of B L_D^{-T} (in place) and z_j; at the end y[rows of B] -= (B L_D^{-T}) z_p.
 * A root (no rows below) needs neither: its columns of L go to the warp's `l_root`
 * (W x (W + 1)), and the warp solves L_Dᵀ x = z_p at the end, writing x instead of z.
 */
template <int W>
void FactorPanelByWarp(bool active, const Panel &info, const Args &args, int wmax, bool any_root,
                       float *l_root, float (*column)[32], float *y_pivot, float *limits,
                       float *xs, int lane) {
  const int col = info.col, w = active ? info.width : 0, h = active ? info.height : 0;
  const bool root = active && h == w;
  float *panel = args.factor + info.offset;
  float *z = args.x;
  float s[W];  // the lane's row from column j on
  #pragma unroll
  for (int c = 0; c < W; ++c) {
    s[c] = c < w && lane < h ? panel[static_cast<int64_t>(c) * h + lane] : 0.f;
  }
  // A's diagonal entry of the lane's row: in the panel itself while no update has reached it.
  float a_ii = 0.f;
  if (info.leaf) {
    #pragma unroll
    for (int c = 0; c < W; ++c) a_ii = c == lane ? s[c] : a_ii;
  } else if (lane < w) {
    a_ii = args.original[col + lane];
  }
  limits[lane] = kZeroPivot * a_ii;
  float y_own = lane < w ? args.y[col + lane] : 0.f;
  column[0][lane] = s[0];
  if (lane == 0) y_pivot[0] = y_own;
  float below_dot = 0.f;  // a row below: its row of B L_D^{-T} times z_p
  float own_scale = 0.f, own_z = 0.f;
  bool failed = false;
  #pragma unroll 1
  for (int j = 0; j < wmax; ++j) {
    #pragma omp barrier
    if (j < w) {
      const float *c = column[j & 1];
      const float pivot = c[j];
      // Only a finite pivot can be a rank deficiency; an infinite one fails below.
      const bool zero = std::isfinite(pivot) && fabsf(pivot) <= limits[j];
      // A rank deficiency fixes the unknown (zero column).
      const float scale = zero ? 0.f : 1.f / sqrtf(pivot);
      const float zj = y_pivot[j & 1] * scale;
      const float lij = lane > j ? s[0] * scale : 0.f;
      if (lane == j) {
        failed = !zero && (!(pivot > 0.f) || !std::isfinite(pivot));
        own_scale = scale;
        own_z = zj;
      }
      if (lane < w) y_own -= lij * zj;
      if (root) {
        if (lane < W) l_root[lane * (W + 1) + j] = lij;  // L(lane, j), 0 for lane <= j
      } else {
        if (lane < w) {
          float *d = args.diagonal + info.diagonal_offset;
          d[j * w + lane] = lane > j ? lij : lane == j ? scale : 0.f;  // column j, coalesced
        } else if (lane < h) {
          panel[static_cast<int64_t>(j) * h + lane] = lij;
          below_dot += lij * zj;
        }
        if (lane == 0) z[col + j] = zj;
      }
      #pragma unroll
      for (int l = 1; l < W; ++l) {
        if (j + l < w && lane >= j + l) s[l] -= lij * (c[j + l] * scale);  // L(j + l, j)
      }
      #pragma unroll
      for (int l = 1; l < W; ++l) s[l - 1] = s[l];
      column[(j + 1) & 1][lane] = s[0];
      if (lane == j + 1) y_pivot[(j + 1) & 1] = y_own;
    }
  }
  if (failed) SetFailure(args.failure);
  if (any_root) {
    // L_Dᵀ x = z_p, lane c for x_c (L(k, c) from l_root).
    float t = own_z, own_x = 0.f;
    for (int k = wmax - 1; k >= 0; --k) {
      if (lane == k) xs[k] = t * own_scale;
      #pragma omp barrier
      const float xk = xs[k];
      if (lane == k) own_x = xk;
      if (root && lane < k && k < w) t -= l_root[k * (W + 1) + lane] * xk;
    }
    if (root && lane < w) z[col + lane] = own_x;
  }
  if (!root && lane >= w && lane < h) {
    AtomicAdd(args.y + args.below_rows[info.rows_offset + lane - w], -below_dot);
  }
}

/**
 * The update of one run of a small panel of at most W columns (the warp version of
 * UpdateKernel): lane i holds below row i of the source's L_b and its target position, and
 * publishes both in `lb_rows` and `positions`; per column of the run, every row at or after
 * the run subtracts its product with that column's row from its target entry (the lower
 * triangle of the target's diagonal block only), by a reduction as in UpdateKernel. L_b is
 * zero past the panel's width, so the products need no guard. Every thread of the team
 * calls it.
 */
template <int W>
void UpdateRunByWarp(bool active, const Run &run, const Args &args, float *lb_rows,
                     int *positions, int lane) {
  Panel source = {}, target = {};
  if (active) {
    source = args.panels[run.source];
    target = args.panels[run.target];
  }
  const int w = source.width, h = source.height, below = h - w;
  // Target position of the lane's row (relmap from the run's first row on), -1 before it.
  const int row_pos = active && lane >= run.begin && lane < below
                          ? args.relmap[run.relmap_offset + lane - run.begin]
                          : -1;
  const float *src = args.factor + source.offset + w;
  float lb[W];
  #pragma unroll
  for (int k = 0; k < W; ++k) {
    lb[k] = k < w && lane < below ? src[static_cast<int64_t>(k) * h + lane] : 0.f;
    lb_rows[lane * (W + 1) + k] = lb[k];
  }
  positions[lane] = row_pos;
  #pragma omp barrier
  if (active) {
    float *dst = args.factor + target.offset;
    for (int j = run.begin; j < run.end; ++j) {
      float acc = 0.f;
      #pragma unroll
      for (int k = 0; k < W; ++k) acc += lb[k] * lb_rows[j * (W + 1) + k];
      const int col_pos = positions[j];
      if (row_pos >= col_pos) {
        AtomicAdd(dst + static_cast<int64_t>(col_pos) * target.height + row_pos, -acc);
      }
    }
  }
}

/**
 * The backward substitution of one small panel of at most W columns (the warp version
 * of BackwardKernel, no accumulator: the warp holds the whole panel). Lane c loads column
 * c of L_b and of L_D and the lanes the solution at the rows below, all before any
 * arithmetic; then lane c takes z_c - L_b[:, c]ᵀ x[rows below], and the warp solves with
 * L_Dᵀ through `xs`. L_b and L_D are zero past the panel's rows and width, so neither step
 * needs a guard. Every thread of the team calls it.
 */
template <int W>
void BackwardPanelByWarp(bool active, const Panel &info, const Args &args, float *x_rows,
                         float *xs, int lane) {
  const int col = info.col, w = active ? info.width : 0, h = active ? info.height : 0;
  const int below = h - w;
  float *x = args.x;
  const int row = lane < below ? args.below_rows[info.rows_offset + lane] : -1;
  const bool own = lane < w;
  const float *lb = args.factor + info.offset + static_cast<int64_t>(own ? lane : 0) * h + w;
  const float *d = args.diagonal + info.diagonal_offset + (own ? lane : 0) * w;  // column-major
  float l_col[32 - 1];  // L_b(r, lane): at most 31 rows below (w >= 1)
  float d_col[W];       // L_D(k, lane), 1 / L_D at k = lane
  #pragma unroll
  for (int r = 0; r < 32 - 1; ++r) l_col[r] = own && r < below ? lb[r] : 0.f;
  #pragma unroll
  for (int k = 0; k < W; ++k) d_col[k] = own && k < w ? d[k] : 0.f;
  x_rows[lane] = row >= 0 ? x[row] : 0.f;
  float t = own ? x[col + lane] : 0.f;
  #pragma omp barrier
  #pragma unroll
  for (int r = 0; r < 32 - 1; ++r) t -= l_col[r] * x_rows[r];
  float own_x = 0.f;
  #pragma unroll
  for (int k = W - 1; k >= 0; --k) {
    if (lane == k) xs[k] = t * d_col[k];
    #pragma omp barrier
    const float xk = xs[k];
    if (lane == k) own_x = xk;
    if (lane < k) t -= d_col[k] * xk;
  }
  if (own) x[col + lane] = own_x;
}

/** The narrowest warp width (8, 16 or 32, at most W) that holds `width` columns. */
template <int W>
inline int NarrowWidth(int width) {
  return W == 8 || width <= 8 ? 8 : W == 16 || width <= 16 ? 16 : 32;
}

#pragma omp end declare target

/**
 * FactorKernel for small panels, one warp each (FactorPanelByWarp, sized by the widest panel
 * of the team up to W, the widest of the launch): an idle panel (row_active) is skipped, an
 * idle root gets its zero solution.
 */
template <int W>
void FactorKernelByWarp(const Args *d_args, const Task *tasks, int count) {
  constexpr int kTeamThreads = 32 * kWarpsPerTeam;
  #pragma omp target teams num_teams((count + kWarpsPerTeam - 1) / kWarpsPerTeam) \
      thread_limit(kTeamThreads) \
      is_device_ptr(d_args, tasks)
  {
    float l_root[kWarpsPerTeam][W * (W + 1)];  // a root's columns of L, per warp
    float column[kWarpsPerTeam][2][32];
    float y_pivot[kWarpsPerTeam][2];
    float limits[kWarpsPerTeam][32];
    float xs[kWarpsPerTeam][32];
    int widths[kWarpsPerTeam], roots[kWarpsPerTeam];
    #pragma omp parallel num_threads(kTeamThreads)
    {
      const Args &args = *d_args;
      const int t = omp_get_thread_num(), lane = t % 32, warp = t / 32;
      if (t == 0 && omp_get_num_threads() != kTeamThreads) SetFailure(args.failure, 2);
      for (int base = omp_get_team_num() * kWarpsPerTeam; base < count;
           base += omp_get_num_teams() * kWarpsPerTeam) {
        const int item = base + warp;
        Panel info = {};
        if (item < count) info = args.panels[tasks[item].index];
        const bool active = PanelActive(item < count, info, args);
        if (item < count && !active && info.height == info.width && lane < info.width) {
          args.x[info.col + lane] = 0.f;
        }
        if (lane == 0) {
          widths[warp] = active ? info.width : 0;
          roots[warp] = active && info.height == info.width;
        }
        #pragma omp barrier
        int wmax = 0;
        bool any_root = false;
        #pragma unroll
        for (int v = 0; v < kWarpsPerTeam; ++v) {
          wmax = std::max(wmax, widths[v]);
          any_root = any_root || roots[v] != 0;
        }
        float *own_root = l_root[warp];
        const int narrow = NarrowWidth<W>(wmax);
        if (narrow == 8) {
          FactorPanelByWarp<8>(active, info, args, wmax, any_root, own_root, column[warp],
                               y_pivot[warp], limits[warp], xs[warp], lane);
        } else if (narrow == 16) {
          FactorPanelByWarp<16>(active, info, args, wmax, any_root, own_root, column[warp],
                                y_pivot[warp], limits[warp], xs[warp], lane);
        } else {
          FactorPanelByWarp<32>(active, info, args, wmax, any_root, own_root, column[warp],
                                y_pivot[warp], limits[warp], xs[warp], lane);
        }
        #pragma omp barrier
      }
    }
  }
}

/**
 * UpdateKernel for the runs of small panels, one warp per run (UpdateRunByWarp, sized by the
 * widest source of the team up to W, the widest of the launch).
 */
template <int W>
void UpdateKernelByWarp(const Args *d_args, const Task *tasks, int count) {
  constexpr int kTeamThreads = 32 * kWarpsPerTeam;
  #pragma omp target teams num_teams((count + kWarpsPerTeam - 1) / kWarpsPerTeam) \
      thread_limit(kTeamThreads) \
      is_device_ptr(d_args, tasks)
  {
    float lb_rows[kWarpsPerTeam][32 * (W + 1)];
    int positions[kWarpsPerTeam][32];
    int widths[kWarpsPerTeam];
    #pragma omp parallel num_threads(kTeamThreads)
    {
      const Args &args = *d_args;
      const int t = omp_get_thread_num(), lane = t % 32, warp = t / 32;
      if (t == 0 && omp_get_num_threads() != kTeamThreads) SetFailure(args.failure, 2);
      for (int base = omp_get_team_num() * kWarpsPerTeam; base < count;
           base += omp_get_num_teams() * kWarpsPerTeam) {
        const int item = base + warp;
        Run run = {};
        Panel source = {};
        if (item < count) {
          run = args.runs[tasks[item].index];
          source = args.panels[run.source];
        }
        // An idle source updates only panels of its own (idle) subproblem.
        const bool active = PanelActive(item < count, source, args);
        if (lane == 0) widths[warp] = active ? source.width : 0;
        #pragma omp barrier
        int wmax = 0;
        #pragma unroll
        for (int v = 0; v < kWarpsPerTeam; ++v) wmax = std::max(wmax, widths[v]);
        const int narrow = NarrowWidth<W>(wmax);
        if (narrow == 8) {
          UpdateRunByWarp<8>(active, run, args, lb_rows[warp], positions[warp], lane);
        } else if (narrow == 16) {
          UpdateRunByWarp<16>(active, run, args, lb_rows[warp], positions[warp], lane);
        } else {
          UpdateRunByWarp<32>(active, run, args, lb_rows[warp], positions[warp], lane);
        }
        #pragma omp barrier
      }
    }
  }
}

/**
 * BackwardKernel for small panels with rows below, one warp each (BackwardPanelByWarp, sized
 * by the widest panel of the team up to W, the widest of the launch).
 */
template <int W>
void BackwardKernelByWarp(const Args *d_args, const Task *tasks, int count) {
  constexpr int kTeamThreads = 32 * kWarpsPerTeam;
  #pragma omp target teams num_teams((count + kWarpsPerTeam - 1) / kWarpsPerTeam) \
      thread_limit(kTeamThreads) \
      is_device_ptr(d_args, tasks)
  {
    float x_rows[kWarpsPerTeam][32];
    float xs[kWarpsPerTeam][32];
    int widths[kWarpsPerTeam];
    #pragma omp parallel num_threads(kTeamThreads)
    {
      const Args &args = *d_args;
      const int t = omp_get_thread_num(), lane = t % 32, warp = t / 32;
      if (t == 0 && omp_get_num_threads() != kTeamThreads) SetFailure(args.failure, 2);
      for (int base = omp_get_team_num() * kWarpsPerTeam; base < count;
           base += omp_get_num_teams() * kWarpsPerTeam) {
        const int item = base + warp;
        Panel info = {};
        if (item < count) info = args.panels[tasks[item].index];
        const bool active = PanelActive(item < count, info, args);
        // Idle panel (not factored): a zero solution.
        if (item < count && !active && lane < info.width) args.x[info.col + lane] = 0.f;
        if (lane == 0) widths[warp] = active ? info.width : 0;
        #pragma omp barrier
        int wmax = 0;
        #pragma unroll
        for (int v = 0; v < kWarpsPerTeam; ++v) wmax = std::max(wmax, widths[v]);
        const int narrow = NarrowWidth<W>(wmax);
        if (narrow == 8) {
          BackwardPanelByWarp<8>(active, info, args, x_rows[warp], xs[warp], lane);
        } else if (narrow == 16) {
          BackwardPanelByWarp<16>(active, info, args, x_rows[warp], xs[warp], lane);
        } else {
          BackwardPanelByWarp<32>(active, info, args, x_rows[warp], xs[warp], lane);
        }
        #pragma omp barrier
      }
    }
  }
}

/** Runs one launch of the plan's program: its phase and executor (a team per task, or a warp). */
inline void LaunchProgramStep(const Launch &launch, const Args *args, const Task *d_tasks) {
  const Task *tasks = d_tasks + launch.first_task;
  const int count = launch.num_tasks;
  const int w = launch.warp_width;
  switch (launch.phase) {
    case Phase::kFactor:
      if (w == 0) {
        FactorKernel(args, tasks, count);
      } else if (w == 8) {
        FactorKernelByWarp<8>(args, tasks, count);
      } else if (w == 16) {
        FactorKernelByWarp<16>(args, tasks, count);
      } else {
        FactorKernelByWarp<32>(args, tasks, count);
      }
      break;
    case Phase::kUpdate:
      if (w == 0) {
        UpdateKernel(args, tasks, count);
      } else if (w == 8) {
        UpdateKernelByWarp<8>(args, tasks, count);
      } else if (w == 16) {
        UpdateKernelByWarp<16>(args, tasks, count);
      } else {
        UpdateKernelByWarp<32>(args, tasks, count);
      }
      break;
    case Phase::kBackward:
      if (w == 0) {
        BackwardKernel(args, tasks, count);
      } else if (w == 8) {
        BackwardKernelByWarp<8>(args, tasks, count);
      } else if (w == 16) {
        BackwardKernelByWarp<16>(args, tasks, count);
      } else {
        BackwardKernelByWarp<32>(args, tasks, count);
      }
      break;
  }
}

}  // namespace
}  // namespace cunls
