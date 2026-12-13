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

#pragma once

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "block_sparse_cholesky_analysis.h"

namespace cunls {
namespace {

constexpr int kThreads = 256;
constexpr int kW = internal::kCholeskyPanelWidth;
constexpr int kR = internal::kCholeskyTileRows;
constexpr int kPad = kW + 1;  // shared-memory row stride: conflict-free column access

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

using Panel = internal::CholeskyPlan::Panel;
using Run = internal::CholeskyPlan::Run;
using Task = internal::CholeskyPlan::Task;
using Launch = internal::CholeskyPlan::Launch;
using Phase = internal::CholeskyPlan::Phase;

using Item = sycl::nd_item<1>;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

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
  int *counter;           ///< Backward substitution: finished CTAs per panel (zero between).
  int *failure;           ///< Set by a non-positive or non-finite pivot.
};

// ---------------------------------------------------------------------------------------------
// The CUDA intrinsics of the kernels.
// ---------------------------------------------------------------------------------------------

inline void Barrier(const Item &it) { sycl::group_barrier(it.get_group()); }

/** A shuffle within the work-item's warp of 32 (a half of a sub-group of 64). */
template <typename T>
inline T WarpShfl(const Item &it, T v, int src) {
  const sycl::sub_group sg = it.get_sub_group();
  const unsigned base = sg.get_local_linear_id() & ~31u;
  return sycl::select_from_group(sg, v, static_cast<size_t>(base | (src & 31u)));
}

template <typename T>
inline T WarpShflXor(const Item &it, T v, int mask) {
  return sycl::permute_group_by_xor(it.get_sub_group(), v, static_cast<unsigned>(mask));
}

/** Whether `p` holds for any work-item of the warp of 32 (all of them active). */
inline bool WarpAny(const Item &it, bool p) {
  int v = p;
  for (int m = 16; m > 0; m /= 2) v |= WarpShflXor(it, v, m);
  return v != 0;
}

/**
 * Orders the local-memory accesses of the work-items of a warp.
 *
 * Some calls are in a branch that only some warps (or only one half of a 64-wide sub-group) take.
 * The SYCL specification requires every work-item of the sub-group to reach a sub-group barrier,
 * so these calls rely on the targets' behavior: a warp is a lockstep unit on NVIDIA (bar.warp.sync)
 * and a wavefront on AMD (wave_barrier).
 */
inline void WarpSync(const Item &it) {
#if defined(__AMDGCN__)
  // DPC++ lowers a sub-group barrier to a work-group barrier (s_barrier) on AMD GPUs
  // (intel/llvm#24146): in a branch of one warp it would pair with the barriers of the other
  // warps. A wavefront runs in lockstep. Use a plain sub-group barrier once the compiler is fixed.
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::sub_group);
  __builtin_amdgcn_wave_barrier();
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::sub_group);
#else
  sycl::group_barrier(it.get_sub_group());
#endif
}

inline void ThreadFence() {
  sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::device);
}

template <typename T>
using GlobalAtomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                      sycl::access::address_space::global_space>;

template <typename T>
inline T AtomicAdd(T *p, T v) {
  return GlobalAtomic<T>(*p).fetch_add(v);
}

inline void AtomicOr(int *p, int v) { GlobalAtomic<int>(*p).fetch_or(v); }

inline void AtomicAddLocal(float *p, float v) {
  sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                   sycl::access::address_space::local_space>(*p)
      .fetch_add(v);
}

/** A load that sees the device-scope atomics of other work-groups (after a fence). */
inline float LoadCoherent(float *p) { return GlobalAtomic<float>(*p).load(); }

inline sycl::float4 LoadFloat4(const float *p, int q) {
  return reinterpret_cast<const sycl::float4 *>(p)[q];
}

// ---------------------------------------------------------------------------------------------

/**
 * Whether any column of a panel is a needed row (SparseLinearSolver::SetRowActivity; always
 * without row activity). Every thread of the CTA (kWarp false) or of the warp calls it.
 */
template <bool kWarp>
bool PanelActive(const Item &it, const Panel &panel, const Args &args) {
  if (args.row_active == nullptr) return true;
  const int i = kWarp ? it.get_local_id(0) % 32 : it.get_local_id(0);
  const bool active = i < panel.width && args.row_active[args.perm[panel.col + i]] != 0;
  return kWarp ? WarpAny(it, active) : sycl::any_of_group(it.get_group(), active);
}

/**
 * Programmatic dependent launch in CUDA (a kernel's prologue overlaps its predecessor); the
 * SYCL kernels run in queue order and this does nothing.
 */
inline void AwaitPredecessor() {}

/** Lets the successor start its prologue in CUDA (programmatic dependent launch); nothing here. */
inline void StartSuccessor() {}

/**
 * out[i] = in[perm[i]]; with `diagonal_slot`, also original[i] = the diagonal entry of A at
 * permuted column i, read from the assembled factor (factor[diagonal_slot[i]], 0 without one)
 * before the factorization updates it.
 */
void PermuteKernel(const Item &it, int n, const int *perm, const float *in, float *out,
                   const int64_t *diagonal_slot, const float *factor, float *original) {
  const int i = it.get_global_id(0);
  if (i < n) {
    out[i] = in[perm[i]];
    if (diagonal_slot != nullptr) {
      const int64_t d = diagonal_slot[i];
      original[i] = d >= 0 ? factor[d] : 0.f;
    }
  }
}

/** out[perm[i]] = in[i]. */
void UnpermuteKernel(const Item &it, int n, const int *perm, const float *in, float *out) {
  const int i = it.get_global_id(0);
  if (i < n) out[perm[i]] = in[i];
}

/** Loads the column-major w x w L_D of a panel into shared memory as ld[row][column] (whole CTA).
 */
void LoadDiagonal(const Item &it, const float *d, int w, float (*ld)[kPad]) {
  const int i = it.get_local_id(0) % kW, c0 = it.get_local_id(0) / kW;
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
 * One warp: v := L_D^{-1} v (forward) or L_D^{-T} v (backward), v in shared
 * memory; ld holds L_D with the reciprocals of its diagonal on the diagonal.
 */
template <bool kTranspose>
void WarpTriangularSolve(const Item &it, const float (*ld)[kPad], int w, float *v) {
  const int lane = it.get_local_id(0) % 32;
  float lo = lane < w ? v[lane] : 0.f, hi = lane + 32 < w ? v[lane + 32] : 0.f;
  for (int s = 0; s < w; ++s) {
    const int k = kTranspose ? w - 1 - s : s;
    const bool owner_hi = k >= 32;
    if (lane == k % 32) {
      if (owner_hi) {
        hi *= ld[k][k];
      } else {
        lo *= ld[k][k];
      }
    }
    const float xk = WarpShfl(it, owner_hi ? hi : lo, k % 32);
    if (kTranspose) {
      if (lane < k) lo -= ld[k][lane] * xk;
      if (lane + 32 < k) hi -= ld[k][lane + 32] * xk;
    } else {
      if (lane > k && lane < w) lo -= ld[lane][k] * xk;
      if (lane + 32 > k && lane + 32 < w) hi -= ld[lane + 32][k] * xk;
    }
  }
  if (lane < w) v[lane] = lo;
  if (lane + 32 < w) v[lane + 32] = hi;
}

/** The shared memory of FactorKernel. */
struct FactorShared {
  float tile[kW + kR + 1][kPad];
  float reciprocal[kW];             // 1 / L_D(k, k)
  alignas(16) float corner[4][4];   // the 4 x 4 diagonal block of a column group
  alignas(16) float group[4][16];   // the 4 columns of a column group
  alignas(16) float limit[kW];      // zero-pivot limits (kZeroPivot)
  float partial[kThreads / kR][kR];
};

/**
 * One CTA per (panel, 64 below rows) of a level: factors the stacked panel
 * [D; B; y_pᵀ] (D the diagonal block, B the CTA's rows below it, y_p the
 * panel's part of the forward-substitution vector): L_D = chol(D), B L_D^{-T}
 * and, as the last row, z_pᵀ = y_pᵀ L_D^{-T} (the forward substitution of the
 * panel comes out of the row solve). Then y[rows of B] -= (B L_D^{-T}) z_p.
 * Every CTA of a panel factors D redundantly; the one with row_begin 0
 * stores L_D (column-major, in `diagonal`, reciprocals on its diagonal) and z_p,
 * each stores its rows of B L_D^{-T} in place. y_p is final: the panels
 * below finished in earlier levels. A root (no rows below) instead solves
 * L_Dᵀ x_p = z_p right away and stores x_p: it has no backward task.
 *
 * Blocked by 16 columns: one warp factors the 16 x 16 diagonal block in
 * groups of 4 columns (a lane per row), a thread per row solves the rows below it, and
 * the trailing columns take the rank-16 update, 3 x 8 outputs per thread
 * with the 16 multipliers of its columns in registers. The upper triangle of
 * D takes garbage that is never read.
 */
void FactorKernel(const Item &it, const Args &args, const Task *tasks, int, FactorShared &sm) {
  constexpr int kRows = kW + kR;  // stacked rows, plus y_pᵀ
  constexpr int kB = 16;          // column block
  auto &tile = sm.tile;
  auto &reciprocal = sm.reciprocal;
  auto &corner = sm.corner;
  auto &group = sm.group;
  auto &limit = sm.limit;
  auto &partial = sm.partial;
  const Task task = tasks[it.get_group(0)];
  const Panel panel_info = args.panels[task.index];
  const int col = panel_info.col, w = panel_info.width, h = panel_info.height;
  const bool root = h == w;
  const int below = sycl::max(0, sycl::min(kR, h - w - task.row_begin));
  const int rows = w + below + 1;  // y_pᵀ last
  float *panel = args.factor + panel_info.offset;
  const int t = it.get_local_id(0), lane = t % 32;
  if (!PanelActive<false>(it, panel_info, args)) {
    // An idle panel is not factored; a root gets its zero solution here.
    if (root && t < w) args.x[col + t] = 0.f;
    return;
  }
  AwaitPredecessor();
  {
    // Lanes along rows (coalesced), all loads in flight before the stores.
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
    const float a_tt = t >= w ? 0.f : panel_info.leaf ? panel[t * h + t] : args.original[col + t];
    limit[t] = kZeroPivot * a_tt;
  }
  Barrier(it);
  for (int kb = 0; kb < w; kb += kB) {
    const int bw = sycl::min(kB, w - kb);
    if (t < 32) {
      // 16 x 16 diagonal block: lane i holds row kb + i.
      float r[kB];
#pragma unroll
      for (int c = 0; c < kB; ++c) r[c] = lane < bw && c <= lane ? tile[kb + lane][kb + c] : 0.f;
      float lim[kB];
#pragma unroll
      for (int q = 0; q < kB / 4; ++q) {
        const sycl::float4 v = LoadFloat4(limit + kb, q);
        lim[4 * q] = v.x();
        lim[4 * q + 1] = v.y();
        lim[4 * q + 2] = v.z();
        lim[4 * q + 3] = v.w();
      }
      // Groups of 4 columns, two warp round trips each: the owner lanes
      // publish the group's 4 x 4 diagonal block, every lane factors it in
      // registers and solves its own row against it, then the 4 columns are
      // published and every row takes the rank-4 update. Lane c keeps the
      // reciprocal and the failure of column c (written after the loop).
      float own_scale = 0.f;
      bool own_failure = false;
#pragma unroll
      for (int c0 = 0; c0 < kB; c0 += 4) {
        if (c0 < bw) {
          if (lane >= c0 && lane < c0 + 4) {
#pragma unroll
            for (int b = 0; b < 4; ++b) corner[lane - c0][b] = r[c0 + b];
          }
          WarpSync(it);
          float a[4][4];
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            const sycl::float4 v = LoadFloat4(corner[x], 0);
            a[x][0] = v.x();
            a[x][1] = v.y();
            a[x][2] = v.z();
            a[x][3] = v.w();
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
            const bool zero = sycl::isfinite(pivot) && sycl::fabs(pivot) <= lim[c0 + b];
            scale[b] = sycl::rsqrt(pivot);
            if (zero) scale[b] = 0.f;
            const bool own = lane == c0 + b;
            own_scale = own ? scale[b] : own_scale;
            own_failure |= own && !zero && (!(pivot > 0.f) || !sycl::isfinite(pivot));
#pragma unroll
            for (int x = b + 1; x < 4; ++x) {
              float v = a[x][b];
#pragma unroll
              for (int q = 0; q < b; ++q) v -= lg[x][q] * lg[b][q];
              lg[x][b] = v * scale[b];
            }
          }
          // The lane's own row of the group's columns (zero above the diagonal).
          float xv[4];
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
          WarpSync(it);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            float lc[kB];
#pragma unroll
            for (int q = c0 / 4 + 1; q < kB / 4; ++q) {
              const sycl::float4 v = LoadFloat4(group[b], q);
              lc[4 * q] = v.x();
              lc[4 * q + 1] = v.y();
              lc[4 * q + 2] = v.z();
              lc[4 * q + 3] = v.w();
            }
#pragma unroll
            for (int j = c0 + 4; j < kB; ++j) r[j] -= xv[b] * lc[j];
            if (lane >= c0 + b) r[c0 + b] = xv[b];
          }
        }
      }
      if (lane < bw) reciprocal[kb + lane] = own_scale;
      if (own_failure) AtomicOr(args.failure, 1);
      if (lane < bw) {
#pragma unroll
        for (int c = 0; c < kB; ++c) {
          if (c <= lane) tile[kb + lane][kb + c] = r[c];
        }
      }
    }
    Barrier(it);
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
    Barrier(it);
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
    Barrier(it);
  }
  StartSuccessor();
  float *zp = tile[rows - 1];
  if (root) {
    // Nothing below the panel: its backward step L_Dᵀ x_p = z_p needs nothing from other
    // panels, so it is taken here (L_D with the reciprocals on its diagonal, in the tile).
    if (t < w) tile[t][t] = reciprocal[t];
    Barrier(it);
    if (t < 32) WarpTriangularSolve<true>(it, tile, w, zp);
    Barrier(it);
    if (t < w) args.x[col + t] = zp[t];
    return;
  }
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
    Barrier(it);
    if (t < below) {
      float sum = 0.f;
#pragma unroll
      for (int s = 0; s < kThreads / kR; ++s) sum += partial[s][t];
      AtomicAdd(args.y + args.below_rows[panel_info.rows_offset + task.row_begin + t], -sum);
    }
  }
}

/** The shared memory of UpdateKernel. */
struct UpdateShared {
  alignas(16) float as[kW][kR];
  alignas(16) float bs[kW][kR];
};

/**
 * One CTA per (run, 64 rows): the update -L_b[rows] L_b[run]ᵀ of a panel
 * into the target panel of the run (rows at or below the run, columns of the
 * run), lower triangle of the target's diagonal block only. Each thread
 * computes 4 x 4 outputs from float4 shared loads (rows 4 tx.., columns
 * 4 ty..), a warp the same 8 columns, so the warps past the run's columns
 * (a short run) skip the product; the tile then goes through shared memory
 * so the reductions into
 * the target run along its rows (coalesced). Reductions (atomic adds without
 * a result: no load on the critical path), which also let two sources of a
 * level update one target; with one source per target the result is exact
 * and deterministic all the same.
 */
void UpdateKernel(const Item &it, const Args &args, const Task *tasks, int, UpdateShared &sm) {
  auto &as = sm.as;
  auto &bs = sm.bs;
  constexpr int kWarps = kThreads / 32;
  const Task task = tasks[it.get_group(0)];
  const Run run = args.runs[task.index];
  const Panel source = args.panels[run.source];
  // An idle source updates only panels of its own (idle) subproblem.
  if (!PanelActive<false>(it, source, args)) return;
  const int w = source.width, h = source.height;
  const int rows = sycl::min(kR, h - w - task.row_begin), cols = run.end - run.begin;
  const float *src = args.factor + source.offset + w;
  const int t = it.get_local_id(0), lane = t % 32, warp = t / 32;
  // Target positions (relative map): of the lane's rows, and of the warp's columns of the run.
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
  AwaitPredecessor();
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
  Barrier(it);
  const int tx = t % 16, ty = t / 16;
  float acc[4][4] = {};
  const int k_end = 8 * (t / 32) < cols ? w : 0;  // the same for the whole warp
  for (int k = 0; k < k_end; ++k) {
    const sycl::float4 a = LoadFloat4(as[k], tx);
    const sycl::float4 b = LoadFloat4(bs[k], ty);
    const float av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int n = 0; n < 4; ++n) acc[m][n] += av[m] * bv[n];
    }
  }
  Barrier(it);
  StartSuccessor();
  // as := the tile, column-major (as[j][i]).
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    reinterpret_cast<sycl::float4 *>(as[4 * ty + n])[tx] =
        sycl::float4(acc[0][n], acc[1][n], acc[2][n], acc[3][n]);
  }
  Barrier(it);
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

/** The shared memory of BackwardKernel. */
struct BackwardShared {
  float ld[kW][kPad];
  float v[kW];  // L_b[rows]ᵀ x[rows], then the panel's solution
  bool last;
};

/**
 * Backward substitution, one CTA per (panel, 64 below rows) of a level
 * (levels in reverse; a root was solved by its factor task): each CTA sums
 * its rows' L_b[rows]ᵀ x[rows] in shared memory, then solves
 * x_p = L_D^{-T} (z_p - sum). The CTAs of a panel taller than one tile add
 * their sums up in `accumulator`, and the last one solves (and resets the
 * accumulator and counter). L_D does not depend on the solution, so a
 * single-tile panel loads it before anything else.
 */
void BackwardKernel(const Item &it, const Args &args, const Task *tasks, int, BackwardShared &sm) {
  auto &ld = sm.ld;
  auto &v = sm.v;
  bool &last = sm.last;
  const Task task = tasks[it.get_group(0)];
  const Panel panel = args.panels[task.index];
  const int col = panel.col, w = panel.width, h = panel.height;
  const int t = it.get_local_id(0), lane = t % 32;
  float *x = args.x;
  if (!PanelActive<false>(it, panel, args)) {
    // Idle panel (not factored): a zero solution, so nothing stale is read.
    if (task.row_begin == 0 && t < w) x[col + t] = 0.f;
    return;
  }
  const int below = sycl::min(kR, h - w - task.row_begin);
  const int tiles = (h - w + kR - 1) / kR;  // a root (no rows below) has no backward task
  if (tiles == 1) LoadDiagonal(it, args.diagonal + panel.diagonal_offset, w, ld);
  if (t < kW) v[t] = 0.f;
  {
    const float *l = args.factor + panel.offset + w + task.row_begin;
    const int r = t % kR, q = t / kR;
    const int row = r < below ? args.below_rows[panel.rows_offset + task.row_begin + r] : -1;
    constexpr int kPerThread = kW / (kThreads / kR);
    float lr[kPerThread];
#pragma unroll
    for (int m = 0; m < kPerThread; ++m) {
      const int k = q + m * (kThreads / kR);
      lr[m] = r < below && k < w ? l[k * h + r] : 0.f;
    }
    AwaitPredecessor();
    const float xr = row >= 0 ? x[row] : 0.f;
    Barrier(it);
#pragma unroll
    for (int m = 0; m < kPerThread; ++m) {
      const int k = q + m * (kThreads / kR);
      float acc = lr[m] * xr;
#pragma unroll
      for (int s = 16; s > 0; s /= 2) acc += WarpShflXor(it, acc, s);
      if (lane == 0 && k < w) AtomicAddLocal(v + k, acc);
    }
  }
  Barrier(it);
  if (tiles > 1) {
    if (t < w) AtomicAdd(args.accumulator + col + t, v[t]);
    ThreadFence();
    Barrier(it);
    if (t == 0) last = AtomicAdd(args.counter + task.index, 1) == tiles - 1;
    Barrier(it);
    if (!last) return;
    ThreadFence();
    LoadDiagonal(it, args.diagonal + panel.diagonal_offset, w, ld);
    if (t < w) {
      v[t] = LoadCoherent(args.accumulator + col + t);
      args.accumulator[col + t] = 0.f;
    }
    if (t == 0) args.counter[task.index] = 0;
    Barrier(it);
  }
  StartSuccessor();
  if (t < w) v[t] = x[col + t] - v[t];
  Barrier(it);
  if (t < 32) WarpTriangularSolve<true>(it, ld, w, v);
  Barrier(it);
  if (t < w) x[col + t] = v[t];
}

/// Small panels (or runs) per CTA of the warp kernels below, one warp each.
constexpr int kWarpsPerBlock = 4;
static_assert(internal::kCholeskySmallPanelRows == 32, "the warp kernels hold a row per lane");

unsigned WarpBlocks(int count) {
  return static_cast<unsigned>((count + kWarpsPerBlock - 1) / kWarpsPerBlock);
}

/**
 * Factors one small panel of at most W columns with one warp (the warp version of
 * FactorKernel). Lane i holds row i of the stacked panel [D; B] (diagonal block, then the
 * rows below it) from the current column on, shifted down after every column, so the
 * column loop stays rolled (a fully unrolled loop nest is bound by instruction fetch when
 * few warps run it). Column j takes its pivot from lane j and the multipliers L(j + l, j)
 * by shuffles, then every row takes the rank-1 update, predicated rather than branched so
 * the shuffles issue back to back. The lanes of the diagonal-block rows also hold the
 * panel's part y_p of the forward substitution and update it like a column:
 * z_j = y_j / L(j, j), y_i -= L(i, j) z_j. The zero-pivot test compares against A's
 * diagonal: from `original`, or from the panel itself for a leaf (no update reached it).
 *
 * A panel with rows below stores each column's results as soon as they are final: its
 * column of L_D (column-major for small panels, one coalesced store; the reciprocal on the
 * diagonal), of B L_D^{-T} (in place) and z_j; at the end y[rows of B] -= (B L_D^{-T}) z_p.
 * A root (no rows below) needs neither: its columns of L go to the warp's shared memory
 * `l_root` (W x (W + 1), row k at k (W + 1): conflict-free by row and by column), and the
 * warp solves L_Dᵀ x = z_p at the end, writing x instead of z (its backward substitution
 * needs nothing from other panels, so none follows).
 */
template <int W>
void FactorPanelByWarp(const Item &it, const Panel &info, const Args &args, float *l_root) {
  const int col = info.col, w = info.width, h = info.height;
  const bool root = h == w;
  const int lane = it.get_local_id(0) % 32;  // the row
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
  const float limit = kZeroPivot * a_ii;
  float y_own = lane < w ? args.y[col + lane] : 0.f;
  float below_dot = 0.f;  // a row below: its row of B L_D^{-T} times z_p
  float own_scale = 0.f, own_z = 0.f;
  bool failed = false;
#pragma unroll 1
  for (int j = 0; j < w; ++j) {
    const float pivot = WarpShfl(it, s[0], j);
    // Only a finite pivot can be a rank deficiency; an infinite one fails below.
    const float pivot_limit = WarpShfl(it, limit, j);
    const bool zero = sycl::isfinite(pivot) && sycl::fabs(pivot) <= pivot_limit;
    float scale;
    scale = sycl::rsqrt(pivot);
    if (zero) scale = 0.f;  // a rank deficiency fixes the unknown (zero column)
    const float zj = WarpShfl(it, y_own, j) * scale;
    const float lij = lane > j ? s[0] * scale : 0.f;
    if (lane == j) {
      failed = !zero && (!(pivot > 0.f) || !sycl::isfinite(pivot));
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
      const float llj = WarpShfl(it, lij, (j + l) & 31);  // L(j + l, j)
      if (j + l < w && lane >= j + l) s[l] -= lij * llj;
    }
#pragma unroll
    for (int l = 1; l < W; ++l) s[l - 1] = s[l];
  }
  if (failed) AtomicOr(args.failure, 1);
  if (root) {
    // L_Dᵀ x = z_p, lane c for x_c (L(k, c) from l_root; columns past the width never read).
    WarpSync(it);
    float t = own_z, own_x = 0.f;
#pragma unroll
    for (int k = W - 1; k >= 0; --k) {
      const float xk = WarpShfl(it, t * own_scale, k);
      if (lane == k) own_x = xk;
      if (lane < k && k < w) t -= l_root[k * (W + 1) + lane] * xk;
    }
    if (lane < w) z[col + lane] = own_x;
  } else if (lane >= w && lane < h) {
    AtomicAdd(args.y + args.below_rows[info.rows_offset + lane - w], -below_dot);
  }
}

/** The shared memory of FactorKernelByWarp. */
template <int W>
struct FactorWarpShared {
  float l_root[kWarpsPerBlock][W * (W + 1)];  // a root's columns of L, per warp
};

/**
 * FactorKernel for small panels, one warp each (FactorPanelByWarp, sized by the panel's width
 * up to W, the widest of the launch: the kernel's registers): an idle panel (row_active) is
 * skipped, an idle root gets its zero solution.
 */
template <int W>
void FactorKernelByWarp(const Item &it, const Args &args, const Task *tasks, int count,
                        FactorWarpShared<W> &sm) {
  auto &l_root = sm.l_root;
  const int item = it.get_group(0) * kWarpsPerBlock + it.get_local_id(0) / 32;
  if (item >= count) return;  // the whole warp
  const Panel info = args.panels[tasks[item].index];
  if (!PanelActive<true>(it, info, args)) {
    const int lane = it.get_local_id(0) % 32;
    if (info.height == info.width && lane < info.width) args.x[info.col + lane] = 0.f;
    return;
  }
  AwaitPredecessor();
  float *own = l_root[it.get_local_id(0) / 32];
  if (W == 8 || info.width <= 8) {
    FactorPanelByWarp<8>(it, info, args, own);
  } else if (W == 16 || info.width <= 16) {
    FactorPanelByWarp<16>(it, info, args, own);
  } else {
    FactorPanelByWarp<32>(it, info, args, own);
  }
  StartSuccessor();
}

/**
 * The update of one run of a small panel of at most W columns (the warp version of
 * UpdateKernel): lane i holds below row i of the source's L_b and its target position;
 * per column of the run, that row's L_b and position come by shuffles (no memory access
 * in the loop), and every row at or after the run subtracts its product from its target
 * entry (the lower triangle of the target's diagonal block only), by a reduction as in
 * UpdateKernel. L_b is zero past the panel's width, so the products need no guard.
 */
template <int W>
void UpdateRunByWarp(const Item &it, const Run &run, const Args &args) {
  const Panel source = args.panels[run.source];
  const int w = source.width, h = source.height, below = h - w;
  const int lane = it.get_local_id(0) % 32;  // the below row
  // Target position of the lane's row (relmap from the run's first row on), -1 before it.
  const int row_pos =
      lane >= run.begin && lane < below ? args.relmap[run.relmap_offset + lane - run.begin] : -1;
  const Panel target = args.panels[run.target];
  float *dst = args.factor + target.offset;
  AwaitPredecessor();
  const float *src = args.factor + source.offset + w;
  float lb[W];
#pragma unroll
  for (int k = 0; k < W; ++k) {
    lb[k] = k < w && lane < below ? src[static_cast<int64_t>(k) * h + lane] : 0.f;
  }
  for (int j = run.begin; j < run.end; ++j) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < W; ++k) acc += lb[k] * WarpShfl(it, lb[k], j);
    const int col_pos = WarpShfl(it, row_pos, j);
    if (row_pos >= col_pos) {
      AtomicAdd(dst + static_cast<int64_t>(col_pos) * target.height + row_pos, -acc);
    }
  }
}

/**
 * UpdateKernel for the runs of small panels, one warp per run (UpdateRunByWarp, sized by the
 * source's width up to W, the widest of the launch).
 */
template <int W>
void UpdateKernelByWarp(const Item &it, const Args &args, const Task *tasks, int count) {
  const int item = it.get_group(0) * kWarpsPerBlock + it.get_local_id(0) / 32;
  if (item >= count) return;  // the whole warp
  const Run run = args.runs[tasks[item].index];
  const Panel source = args.panels[run.source];
  // An idle source updates only panels of its own (idle) subproblem.
  if (!PanelActive<true>(it, source, args)) return;
  if (W == 8 || source.width <= 8) {
    UpdateRunByWarp<8>(it, run, args);
  } else if (W == 16 || source.width <= 16) {
    UpdateRunByWarp<16>(it, run, args);
  } else {
    UpdateRunByWarp<32>(it, run, args);
  }
  StartSuccessor();
}

/**
 * The backward substitution of one small panel of at most W columns (the warp version
 * of BackwardKernel, no accumulator: the warp holds the whole panel). Lane c loads column
 * c of L_b and of L_D and the lanes the solution at the rows below, all before any
 * arithmetic; then lane c takes z_c - L_b[:, c]ᵀ x[rows below], and the warp solves with
 * L_Dᵀ by shuffles. L_b and L_D are zero past the panel's rows and width, so neither step
 * needs a guard.
 */
template <int W>
void BackwardPanelByWarp(const Item &it, const Panel &info, const Args &args) {
  const int col = info.col, w = info.width, h = info.height, below = h - w;
  const int lane = it.get_local_id(0) % 32;  // the column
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
  AwaitPredecessor();
  const float x_below = row >= 0 ? x[row] : 0.f;
  float t = own ? x[col + lane] : 0.f;
#pragma unroll
  for (int r = 0; r < 32 - 1; ++r) t -= l_col[r] * WarpShfl(it, x_below, r);
  float own_x = 0.f;
#pragma unroll
  for (int k = W - 1; k >= 0; --k) {
    const float xk = WarpShfl(it, t * d_col[k], k);
    if (lane == k) own_x = xk;
    if (lane < k) t -= d_col[k] * xk;
  }
  if (own) x[col + lane] = own_x;
}

/**
 * BackwardKernel for small panels with rows below, one warp each (BackwardPanelByWarp, sized
 * by the panel's width up to W, the widest of the launch).
 */
template <int W>
void BackwardKernelByWarp(const Item &it, const Args &args, const Task *tasks, int count) {
  const int item = it.get_group(0) * kWarpsPerBlock + it.get_local_id(0) / 32;
  if (item >= count) return;  // the whole warp
  const Panel info = args.panels[tasks[item].index];
  if (!PanelActive<true>(it, info, args)) {
    // Idle panel (not factored): a zero solution.
    if (it.get_local_id(0) % 32 < info.width) args.x[info.col + it.get_local_id(0) % 32] = 0.f;
    return;
  }
  if (W == 8 || info.width <= 8) {
    BackwardPanelByWarp<8>(it, info, args);
  } else if (W == 16 || info.width <= 16) {
    BackwardPanelByWarp<16>(it, info, args);
  } else {
    BackwardPanelByWarp<32>(it, info, args);
  }
  StartSuccessor();
}

// ---------------------------------------------------------------------------------------------
// Launches (KernelOf and the launch loop of SolveStoredMatrix in the CUDA version).
// ---------------------------------------------------------------------------------------------

/** Largest entry of the device's sub-group sizes, or 0 when it lists none. */
int SelectSubGroupSize(const sycl::queue &q) {
  const auto sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  if (sizes.empty()) return 0;
  return static_cast<int>(*std::max_element(sizes.begin(), sizes.end()));
}

/** A kernel with its shared memory (one allocation per work-group), for sub-groups of SG. */
template <int SG, typename Shared, typename F>
void Submit(sycl::queue &q, const sycl::nd_range<1> &range, F f) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<Shared, 1> shared(sycl::range<1>(1), cgh);
    cgh.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
      f(it, shared[0]);
    });
  });
}

/** A kernel without shared memory, for sub-groups of SG. */
template <int SG, typename F>
void Submit(sycl::queue &q, const sycl::nd_range<1> &range, F f) {
  q.parallel_for(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
    f(it);
  });
}

template <int SG, int W>
void LaunchWarpKernel(sycl::queue &q, Phase phase, const sycl::nd_range<1> &range,
                      const Args &args, const Task *tasks, int count) {
  switch (phase) {
    case Phase::kFactor:
      Submit<SG, FactorWarpShared<W>>(q, range, [=](const Item &it, FactorWarpShared<W> &sm) {
        FactorKernelByWarp<W>(it, args, tasks, count, sm);
      });
      break;
    case Phase::kUpdate:
      Submit<SG>(q, range, [=](const Item &it) { UpdateKernelByWarp<W>(it, args, tasks, count); });
      break;
    case Phase::kBackward:
      Submit<SG>(q, range,
                 [=](const Item &it) { BackwardKernelByWarp<W>(it, args, tasks, count); });
      break;
  }
}

/** Launches one step of the plan's program: its phase and executor (a CTA per task, or a warp
 * of a width), with sub-groups of SG. */
template <int SG>
void LaunchProgramStep(sycl::queue &q, const Launch &launch, const Args &args,
                       const Task *all_tasks) {
  const bool warp = launch.warp_width != 0;
  const size_t threads = warp ? 32 * kWarpsPerBlock : kThreads;
  const size_t blocks = warp ? WarpBlocks(launch.num_tasks) : launch.num_tasks;
  const sycl::nd_range<1> range(blocks * threads, threads);
  const Task *tasks = all_tasks + launch.first_task;
  const int count = launch.num_tasks;
  switch (launch.warp_width) {
    case 0:
      switch (launch.phase) {
        case Phase::kFactor:
          Submit<SG, FactorShared>(q, range, [=](const Item &it, FactorShared &sm) {
            FactorKernel(it, args, tasks, count, sm);
          });
          break;
        case Phase::kUpdate:
          Submit<SG, UpdateShared>(q, range, [=](const Item &it, UpdateShared &sm) {
            UpdateKernel(it, args, tasks, count, sm);
          });
          break;
        case Phase::kBackward:
          Submit<SG, BackwardShared>(q, range, [=](const Item &it, BackwardShared &sm) {
            BackwardKernel(it, args, tasks, count, sm);
          });
          break;
      }
      break;
    case 8:
      LaunchWarpKernel<SG, 8>(q, launch.phase, range, args, tasks, count);
      break;
    case 16:
      LaunchWarpKernel<SG, 16>(q, launch.phase, range, args, tasks, count);
      break;
    default:
      LaunchWarpKernel<SG, 32>(q, launch.phase, range, args, tasks, count);
      break;
  }
}

/** LaunchProgramStep<SG>() for the sub-group size SelectSubGroupSize() chose. */
void LaunchProgramStep(sycl::queue &q, int sub_group_size, const Launch &launch,
                       const Args &args, const Task *all_tasks) {
  if (sub_group_size == 64) {
    LaunchProgramStep<64>(q, launch, args, all_tasks);
  } else {
    LaunchProgramStep<32>(q, launch, args, all_tasks);
  }
}

}  // namespace
}  // namespace cunls
