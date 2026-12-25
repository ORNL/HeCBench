/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Batched 7-DoF Damped-Least-Squares (DLS) multi-seed inverse kinematics benchmark
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#include "reference.h"

using namespace inversek7j;

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err));                                 \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

/// Evaluates all (target, seed) DLS IK candidates and writes coalesced outputs.
__global__ void ik_kernel(const SolveInput* __restrict__ inputs,
                          float* __restrict__ candidates,
                          float* __restrict__ scores,
                          int blocks_per_target,
                          int num_seeds) {
  const int target = blockIdx.x / blocks_per_target;
  const int seed = (blockIdx.x % blocks_per_target) * blockDim.x + threadIdx.x;
  if (seed >= num_seeds) return;

  evaluate_candidate(inputs, candidates, scores, num_seeds, target, seed);
}

/// Selects the lowest-score seed per target (tie-breaking by seed index) with hold fallback.
__global__ void select_kernel(const SolveInput* __restrict__ inputs,
                              const float* __restrict__ candidates,
                              const float* __restrict__ scores,
                              float* __restrict__ q_out,
                              int num_seeds) {
  __shared__ float best_scores[kThreads];
  __shared__ int best_seeds[kThreads];

  const int target = blockIdx.x;
  const int lane = threadIdx.x;
  const std::size_t score_base = static_cast<std::size_t>(target) * num_seeds;

  float best_score = kInvalidScore;
  int best_seed = num_seeds;
  for (int seed = lane; seed < num_seeds; seed += kThreads) {
    const float score = scores[score_base + seed];
    if (score < best_score) {
      best_score = score;
      best_seed = seed;
    }
  }
  best_scores[lane] = best_score;
  best_seeds[lane] = best_seed;
  __syncthreads();

  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      const float other_score = best_scores[lane + stride];
      const int other_seed = best_seeds[lane + stride];
      if (other_score < best_scores[lane] ||
          (other_score == best_scores[lane] && other_seed < best_seeds[lane])) {
        best_scores[lane] = other_score;
        best_seeds[lane] = other_seed;
      }
    }
    __syncthreads();
  }

  if (lane == 0) {
    write_selected(inputs, candidates, q_out, num_seeds, target, best_seeds[0], best_scores[0]);
  }
}

int main(int argc, char* argv[]) {
  const Arguments args = parse_arguments(argc, argv);
  const int num_targets = args.num_targets;
  const int num_seeds = args.num_seeds;
  const int repeat = args.repeat;
  const int blocks_per_target = (num_seeds - 1) / kThreads + 1;

  const std::vector<SolveInput> h_inputs = make_inputs(num_targets);
  const std::size_t total_seeds = static_cast<std::size_t>(num_targets) * num_seeds;
  const std::size_t cand_bytes = total_seeds * kJoints * sizeof(float);
  const std::size_t score_bytes = total_seeds * sizeof(float);
  const std::size_t input_bytes = static_cast<std::size_t>(num_targets) * sizeof(SolveInput);
  const std::size_t out_bytes = static_cast<std::size_t>(num_targets) * kJoints * sizeof(float);

  SolveInput* d_inputs = nullptr;
  float* d_candidates = nullptr;
  float* d_scores = nullptr;
  float* d_q_out = nullptr;

  CUDA_CHECK(cudaMalloc(&d_inputs, input_bytes));
  CUDA_CHECK(cudaMalloc(&d_candidates, cand_bytes));
  CUDA_CHECK(cudaMalloc(&d_scores, score_bytes));
  CUDA_CHECK(cudaMalloc(&d_q_out, out_bytes));
  CUDA_CHECK(cudaMemcpy(d_inputs, h_inputs.data(), input_bytes, cudaMemcpyHostToDevice));

  // One-dimensional grid: the y and z dimensions are limited to 65535 blocks.
  const dim3 ik_grid(blocks_per_target * num_targets);
  const dim3 ik_block(kThreads);
  const dim3 sel_grid(num_targets);
  const dim3 sel_block(kThreads);

  // Warmup
  ik_kernel<<<ik_grid, ik_block>>>(d_inputs, d_candidates, d_scores, blocks_per_target, num_seeds);
  CUDA_CHECK(cudaGetLastError());
  select_kernel<<<sel_grid, sel_block>>>(d_inputs, d_candidates, d_scores, d_q_out, num_seeds);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_q_out(static_cast<std::size_t>(num_targets) * kJoints);
  std::vector<float> h_scores(total_seeds);
  std::vector<float> h_candidates(total_seeds * kJoints);
  CUDA_CHECK(cudaMemcpy(h_q_out.data(), d_q_out, out_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, score_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_candidates.data(), d_candidates, cand_bytes, cudaMemcpyDeviceToHost));

  const bool ok = verify(h_inputs, num_seeds, h_candidates, h_scores, h_q_out);
  if (ok) {
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
      ik_kernel<<<ik_grid, ik_block>>>(d_inputs, d_candidates, d_scores, blocks_per_target, num_seeds);
      select_kernel<<<sel_grid, sel_block>>>(d_inputs, d_candidates, d_scores, d_q_out, num_seeds);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaGetLastError());

    report_time(args, std::chrono::duration<double, std::nano>(end - start).count());
  }

  CUDA_CHECK(cudaFree(d_inputs));
  CUDA_CHECK(cudaFree(d_candidates));
  CUDA_CHECK(cudaFree(d_scores));
  CUDA_CHECK(cudaFree(d_q_out));

  return ok ? 0 : 1;
}
