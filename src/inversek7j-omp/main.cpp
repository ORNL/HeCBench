/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Batched 7-DoF Damped-Least-Squares (DLS) multi-seed inverse kinematics benchmark
 */

#include <chrono>
#include <vector>

#include "reference.h"

using namespace inversek7j;

/// Evaluates all (target, seed) DLS IK candidates and writes coalesced outputs.
void ik_kernel(const SolveInput* inputs, float* candidates, float* scores,
               int num_targets, int num_seeds) {
  #pragma omp target teams distribute parallel for collapse(2)
  for (int target = 0; target < num_targets; ++target) {
    for (int seed = 0; seed < num_seeds; ++seed) {
      evaluate_candidate(inputs, candidates, scores, num_seeds, target, seed);
    }
  }
}

/// Selects the lowest-score seed per target (tie-breaking by seed index) with hold fallback.
void select_kernel(const SolveInput* inputs, const float* candidates, const float* scores,
                   float* q_out, int num_targets, int num_seeds) {
  // Teams have as many threads as the blocks of the other versions. ik_kernel keeps the default
  // limit, because some runtimes do not launch more teams to make up for smaller ones.
  #pragma omp target teams distribute thread_limit(kThreads)
  for (int target = 0; target < num_targets; ++target) {
    const std::size_t score_base = static_cast<std::size_t>(target) * num_seeds;

    float best_score = kInvalidScore;
    #pragma omp parallel for reduction(min : best_score)
    for (int seed = 0; seed < num_seeds; ++seed) {
      if (scores[score_base + seed] < best_score) best_score = scores[score_base + seed];
    }
    int best_seed = num_seeds;
    #pragma omp parallel for reduction(min : best_seed)
    for (int seed = 0; seed < num_seeds; ++seed) {
      if (scores[score_base + seed] == best_score && seed < best_seed) best_seed = seed;
    }

    write_selected(inputs, candidates, q_out, num_seeds, target, best_seed, best_score);
  }
}

int main(int argc, char* argv[]) {
  const Arguments args = parse_arguments(argc, argv);
  const int num_targets = args.num_targets;
  const int num_seeds = args.num_seeds;
  const int repeat = args.repeat;

  const std::vector<SolveInput> h_inputs = make_inputs(num_targets);
  const std::size_t total_seeds = static_cast<std::size_t>(num_targets) * num_seeds;
  const std::size_t cand_size = total_seeds * kJoints;
  const std::size_t out_size = static_cast<std::size_t>(num_targets) * kJoints;

  std::vector<float> h_q_out(out_size);
  std::vector<float> h_scores(total_seeds);
  std::vector<float> h_candidates(cand_size);
  const SolveInput* inputs = h_inputs.data();
  float* candidates = h_candidates.data();
  float* scores = h_scores.data();
  float* q_out = h_q_out.data();

  bool ok = false;
  #pragma omp target data map(to: inputs[0:num_targets]) \
                          map(alloc: candidates[0:cand_size], scores[0:total_seeds], \
                                     q_out[0:out_size])
  {
    // Warmup
    ik_kernel(inputs, candidates, scores, num_targets, num_seeds);
    select_kernel(inputs, candidates, scores, q_out, num_targets, num_seeds);

    #pragma omp target update from(candidates[0:cand_size], scores[0:total_seeds], \
                                   q_out[0:out_size])
    ok = verify(h_inputs, num_seeds, h_candidates, h_scores, h_q_out);

    if (ok) {
      auto start = std::chrono::steady_clock::now();
      for (int r = 0; r < repeat; ++r) {
        ik_kernel(inputs, candidates, scores, num_targets, num_seeds);
        select_kernel(inputs, candidates, scores, q_out, num_targets, num_seeds);
      }
      auto end = std::chrono::steady_clock::now();

      report_time(args, std::chrono::duration<double, std::nano>(end - start).count());
    }
  }

  return ok ? 0 : 1;
}
