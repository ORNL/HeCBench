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

#include <cstddef>
#include <sycl/sycl.hpp>

namespace cunls {
namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxWarpsPerBlock = 8;
constexpr size_t kMaxSharedBytes = 48 * 1024;

using Item = sycl::nd_item<1>;

/** Orders the local-memory accesses of the work-items of a warp. */
inline void WarpSync(const Item &it) {
#if defined(__AMDGCN__)
  // DPC++ lowers a sub-group barrier to a work-group barrier (s_barrier) on AMD GPUs
  // (intel/llvm#24146): past the early return of the idle warps it would wait for them. A
  // wavefront runs in lockstep. Use a plain sub-group barrier once the compiler is fixed.
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::sub_group);
  __builtin_amdgcn_wave_barrier();
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::sub_group);
#else
  sycl::group_barrier(it.get_sub_group());
#endif
}

inline void AtomicAdd(float *p, float v) {
  // On NVIDIA, build with -mllvm -nvptx-allow-ftz-atomics (see the Makefile) so this lowers
  // to atom.add.f32 like CUDA's atomicAdd, not to a compare-and-swap loop.
  sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(*p)
      .fetch_add(v);
}

// ============================================================================
// Assembly kernel
// ============================================================================

/**
 * One warp per factor.
 *
 * Stages `J_f` (m x n, row-major) and `r_f` in shared memory, then has the 32
 * lanes cooperatively evaluate the n^2 entries of `H_f = J_f^T J_f` and the n
 * entries of `b_f = -J_f^T r_f`, scattering each with a single atomicAdd.
 *
 * Per-factor global atomics drop from `m * n^2` (one per residual row per
 * column pair) to `n^2 + n`, and consecutive lanes hit consecutive slots within
 * a block-pair run.
 *
 * The two storage layouts differ only in how a `(row, column)` pair becomes an
 * offset into the value array, so they share everything else:
 *  - scalar CSR: `row_offsets[row] + write_offset + column_in_block`
 *  - block BSR:  the enclosing tile is
 *    `row_offsets[row / b] + write_offset + column_in_block / b`, and the entry
 *    sits at `(row % b) * b + column_in_block % b` inside it.
 * `row / b`, `row % b` and their column counterparts are precomputed per local
 * column, so the inner loop stays free of integer division.
 *
 * @tparam kBlockStorage Selects BSR addressing.
 */
template <bool kBlockStorage>
void AssembleBlockHessianKernel(
    const Item &it, int num_factors, int residual_dim, int tangent_dim, int num_blocks,
    int block_size, const float *__restrict__ jacobians, const float *__restrict__ residuals,
    const int *__restrict__ block_of_col, const int *__restrict__ offset_in_block,
    const int *__restrict__ tile_of_col, const int *__restrict__ sub_of_col,
    const int *__restrict__ triangular_pairs, const int *__restrict__ factor_cols,
    const int *__restrict__ write_offsets, const int *__restrict__ row_offsets,
    float *__restrict__ hessian_values, float *__restrict__ rhs,
    unsigned char *s_arena) {
  const int thread = it.get_local_id(0);
  const int threads = it.get_local_range(0);
  const int lane = thread & (kWarpSize - 1);
  const int warp_in_block = thread / kWarpSize;
  const int warps_per_block = threads / kWarpSize;
  const int num_pairs = tangent_dim * (tangent_dim + 1) / 2;

  // Block-wide: these tables depend only on the batch's block layout, not on
  // the factor, so they are loaded once per thread block.
  int *s_block_of_col = reinterpret_cast<int *>(s_arena);
  int *s_offset_in_block = s_block_of_col + tangent_dim;
  int *s_tile_of_col = s_offset_in_block + tangent_dim;
  int *s_sub_of_col = s_tile_of_col + tangent_dim;
  int *s_triangular = s_sub_of_col + tangent_dim;
  for (int i = thread; i < tangent_dim; i += threads) {
    s_block_of_col[i] = block_of_col[i];
    s_offset_in_block[i] = offset_in_block[i];
    if (kBlockStorage) {
      s_tile_of_col[i] = tile_of_col[i];
      s_sub_of_col[i] = sub_of_col[i];
    }
  }
  for (int i = thread; i < num_pairs; i += threads) {
    s_triangular[i] = triangular_pairs[i];
  }
  sycl::group_barrier(it.get_group());

  const int factor = it.get_group(0) * warps_per_block + warp_in_block;
  if (factor >= num_factors) {
    return;
  }

  // Per-warp arena: J (residual_dim*tangent_dim floats), r (residual_dim floats), row starts
  // (tangent_dim ints), global columns (tangent_dim ints), block-pair write offsets
  // (num_blocks*num_blocks ints).
  const int per_warp_ints =
      residual_dim * tangent_dim + residual_dim + 2 * tangent_dim + num_blocks * num_blocks;
  unsigned char *s_warp =
      s_arena + sizeof(int) * (static_cast<size_t>(4) * tangent_dim + num_pairs +
                               static_cast<size_t>(warp_in_block) * per_warp_ints);
  float *s_jacobian = reinterpret_cast<float *>(s_warp);
  float *s_residual = s_jacobian + residual_dim * tangent_dim;
  int *s_row_start = reinterpret_cast<int *>(s_residual + residual_dim);
  int *s_global_col = s_row_start + tangent_dim;
  int *s_write_offset = s_global_col + tangent_dim;

  const float *j_src = jacobians + static_cast<size_t>(factor) * residual_dim * tangent_dim;
  for (int i = lane; i < residual_dim * tangent_dim; i += kWarpSize) {
    s_jacobian[i] = j_src[i];
  }
  const float *r_src = residuals + static_cast<size_t>(factor) * residual_dim;
  for (int i = lane; i < residual_dim; i += kWarpSize) {
    s_residual[i] = r_src[i];
  }
  const int *wo_src = write_offsets + static_cast<size_t>(factor) * num_blocks * num_blocks;
  for (int i = lane; i < num_blocks * num_blocks; i += kWarpSize) {
    s_write_offset[i] = wo_src[i];
  }
  const int *cols_src = factor_cols + static_cast<size_t>(factor) * num_blocks;
  for (int p = lane; p < tangent_dim; p += kWarpSize) {
    int col = cols_src[s_block_of_col[p]];
    if (col < 0) {
      // Constant state: this row and column of H_f are dropped.
      s_global_col[p] = -1;
      s_row_start[p] = -1;
    } else {
      int global_col = col + s_offset_in_block[p];
      s_global_col[p] = global_col;
      // `col` is a multiple of block_size, so the tile row is
      // col / b + offset / b and the in-tile row is offset % b.
      s_row_start[p] = kBlockStorage ? row_offsets[col / block_size + s_tile_of_col[p]]
                                     : row_offsets[global_col];
    }
  }
  WarpSync(it);

  for (int p = lane; p < tangent_dim; p += kWarpSize) {
    if (s_global_col[p] < 0) {
      continue;
    }
    float acc = 0.f;
    for (int k = 0; k < residual_dim; k++) {
      acc = sycl::fma(s_jacobian[k * tangent_dim + p], s_residual[k], acc);
    }
    AtomicAdd(&rhs[s_global_col[p]], -acc);
  }

  for (int idx = lane; idx < num_pairs; idx += kWarpSize) {
    const int packed = s_triangular[idx];
    const int p = packed >> 16;
    const int q = packed & 0xFFFF;
    if (s_row_start[p] < 0 || s_row_start[q] < 0) {
      continue;
    }
    float acc = 0.f;
    for (int k = 0; k < residual_dim; k++) {
      acc = sycl::fma(s_jacobian[k * tangent_dim + p], s_jacobian[k * tangent_dim + q], acc);
    }
    const int block_p = s_block_of_col[p];
    const int block_q = s_block_of_col[q];
    if (kBlockStorage) {
      const int tile_area = block_size * block_size;
      AtomicAdd(&hessian_values[static_cast<size_t>(s_row_start[p] +
                                                    s_write_offset[block_p * num_blocks + block_q] +
                                                    s_tile_of_col[q]) *
                                    tile_area +
                                s_sub_of_col[p] * block_size + s_sub_of_col[q]],
                acc);
      if (p != q) {
        AtomicAdd(
            &hessian_values[static_cast<size_t>(s_row_start[q] +
                                                s_write_offset[block_q * num_blocks + block_p] +
                                                s_tile_of_col[p]) *
                                tile_area +
                            s_sub_of_col[q] * block_size + s_sub_of_col[p]],
            acc);
      }
    } else {
      AtomicAdd(&hessian_values[s_row_start[p] + s_write_offset[block_p * num_blocks + block_q] +
                                s_offset_in_block[q]],
                acc);
      if (p != q) {
        AtomicAdd(&hessian_values[s_row_start[q] + s_write_offset[block_q * num_blocks + block_p] +
                                  s_offset_in_block[p]],
                  acc);
      }
    }
  }
}

}  // namespace
}  // namespace cunls
