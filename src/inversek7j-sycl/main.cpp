/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Batched 7-DoF Damped-Least-Squares (DLS) multi-seed inverse kinematics benchmark
 */

#include <chrono>
#include <cstdio>
#include <vector>
#include <sycl/sycl.hpp>

#include "reference.h"

using namespace inversek7j;

/// Evaluates all (target, seed) DLS IK candidates and writes coalesced outputs.
void ik_kernel(sycl::queue& q, sycl::nd_range<1> range,
               const SolveInput* inputs, float* candidates, float* scores,
               int blocks_per_target, int num_seeds) {
  q.parallel_for(range, [=](sycl::nd_item<1> item) {
    const int block = item.get_group(0);
    const int target = block / blocks_per_target;
    const int seed = (block % blocks_per_target) * item.get_local_range(0) + item.get_local_id(0);
    if (seed >= num_seeds) return;

    evaluate_candidate(inputs, candidates, scores, num_seeds, target, seed);
  });
}

/// Selects the lowest-score seed per target (tie-breaking by seed index) with hold fallback.
void select_kernel(sycl::queue& q, sycl::nd_range<1> range,
                   const SolveInput* inputs, const float* candidates, const float* scores,
                   float* q_out, int num_seeds) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> best_scores(sycl::range<1>(kThreads), cgh);
    sycl::local_accessor<int, 1> best_seeds(sycl::range<1>(kThreads), cgh);
    cgh.parallel_for(range, [=](sycl::nd_item<1> item) {
      const int target = item.get_group(0);
      const int lane = item.get_local_id(0);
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
      sycl::group_barrier(item.get_group());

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
        sycl::group_barrier(item.get_group());
      }

      if (lane == 0) {
        write_selected(inputs, candidates, q_out, num_seeds, target, best_seeds[0], best_scores[0]);
      }
    });
  });
}

int main(int argc, char* argv[]) {
  const Arguments args = parse_arguments(argc, argv);
  const int num_targets = args.num_targets;
  const int num_seeds = args.num_seeds;
  const int repeat = args.repeat;
  const int blocks_per_target = (num_seeds - 1) / kThreads + 1;

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  const std::vector<SolveInput> h_inputs = make_inputs(num_targets);
  const std::size_t total_seeds = static_cast<std::size_t>(num_targets) * num_seeds;
  const std::size_t cand_size = total_seeds * kJoints;
  const std::size_t out_size = static_cast<std::size_t>(num_targets) * kJoints;

  SolveInput* d_inputs = sycl::malloc_device<SolveInput>(num_targets, q);
  float* d_candidates = sycl::malloc_device<float>(cand_size, q);
  float* d_scores = sycl::malloc_device<float>(total_seeds, q);
  float* d_q_out = sycl::malloc_device<float>(out_size, q);
  if (!d_inputs || !d_candidates || !d_scores || !d_q_out) {
    std::fprintf(stderr, "Device memory allocation failed.\n");
    return 1;
  }
  q.copy(h_inputs.data(), d_inputs, num_targets);

  const sycl::range<1> lws(kThreads);
  const sycl::nd_range<1> ik_range(sycl::range<1>(blocks_per_target * num_targets) * lws, lws);
  const sycl::nd_range<1> sel_range(sycl::range<1>(num_targets) * lws, lws);

  // Warmup
  ik_kernel(q, ik_range, d_inputs, d_candidates, d_scores, blocks_per_target, num_seeds);
  select_kernel(q, sel_range, d_inputs, d_candidates, d_scores, d_q_out, num_seeds);
  q.wait_and_throw();

  std::vector<float> h_q_out(out_size);
  std::vector<float> h_scores(total_seeds);
  std::vector<float> h_candidates(cand_size);
  q.copy(d_q_out, h_q_out.data(), out_size);
  q.copy(d_scores, h_scores.data(), total_seeds);
  q.copy(d_candidates, h_candidates.data(), cand_size);
  q.wait_and_throw();

  const bool ok = verify(h_inputs, num_seeds, h_candidates, h_scores, h_q_out);
  if (ok) {
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
      ik_kernel(q, ik_range, d_inputs, d_candidates, d_scores, blocks_per_target, num_seeds);
      select_kernel(q, sel_range, d_inputs, d_candidates, d_scores, d_q_out, num_seeds);
    }
    q.wait_and_throw();
    auto end = std::chrono::steady_clock::now();

    report_time(args, std::chrono::duration<double, std::nano>(end - start).count());
  }

  sycl::free(d_inputs, q);
  sycl::free(d_candidates, q);
  sycl::free(d_scores, q);
  sycl::free(d_q_out, q);

  return ok ? 0 : 1;
}
