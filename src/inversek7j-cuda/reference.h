/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kinematics.h"

namespace inversek7j {

/// Threads per block (work-items per work-group).
inline constexpr int kThreads = 64;

struct Arguments {
  int num_targets;
  int num_seeds;
  int repeat;
};

/// Reads the arguments, or exits when they are invalid.
inline Arguments parse_arguments(int argc, char* argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <num_targets> <num_seeds> <repeat>\n", argv[0]);
    std::exit(1);
  }
  const Arguments args{std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3])};
  if (args.num_targets <= 0 || args.num_seeds <= 0 || args.repeat <= 0) {
    std::fprintf(stderr, "All arguments must be positive integers.\n");
    std::exit(1);
  }
  // Some runtimes limit the total number of threads of a launch to 32 bits.
  const long long seeds_rounded_up = ((args.num_seeds - 1LL) / kThreads + 1) * kThreads;
  if (seeds_rounded_up > INT_MAX / args.num_targets) {
    std::fprintf(stderr, "The problem size exceeds the launch limit.\n");
    std::exit(1);
  }
  return args;
}

inline std::vector<SolveInput> make_inputs(int num_targets) {
  // The measured and target joints are independent and uniform over the joint limits, so every
  // target is reachable but usually far from the measured pose.
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
  const ArmModelT<double> ref_model;

  std::vector<SolveInput> inputs(num_targets);
  for (int t = 0; t < num_targets; ++t) {
    double measured_q[kJoints];
    double target_q[kJoints];
    for (int j = 0; j < kJoints; ++j) {
      const double range = kMaxPositionRad[j] - kMinPositionRad[j];
      measured_q[j] = kMinPositionRad[j] + unit_dist(rng) * range;
      target_q[j] = kMinPositionRad[j] + unit_dist(rng) * range;
    }
    Mat4T<double> ee{};
    Mat4T<double> frames[kJoints + 1]{};
    ref_model.forward(target_q, ee, frames);
    double target_p[3] = {ee[3], ee[7], ee[11]};
    double target_R[9] = {ee[0], ee[1], ee[2],
                          ee[4], ee[5], ee[6],
                          ee[8], ee[9], ee[10]};
    inputs[t] = make_solve_input(measured_q, target_p, target_R);
  }
  return inputs;
}

inline void solve_reference_cpu(const std::vector<SolveInput>& inputs, int num_seeds,
                                std::vector<float>& q_out) {
  const int num_targets = static_cast<int>(inputs.size());
  q_out.resize(static_cast<std::size_t>(num_targets) * kJoints);
  std::vector<float> candidates(q_out.size() * num_seeds);
  std::vector<float> scores(static_cast<std::size_t>(num_targets) * num_seeds);
  for (int t = 0; t < num_targets; ++t) {
    float best_score = kInvalidScore;
    int best_seed = num_seeds;
    for (int seed = 0; seed < num_seeds; ++seed) {
      evaluate_candidate(inputs.data(), candidates.data(), scores.data(), num_seeds, t, seed);
      const float score = scores[static_cast<std::size_t>(t) * num_seeds + seed];
      if (score < best_score) {
        best_score = score;
        best_seed = seed;
      }
    }
    write_selected(inputs.data(), candidates.data(), q_out.data(), num_seeds, t, best_seed,
                   best_score);
  }
}

inline void report_time(const Arguments& args, double total_ns) {
  const std::size_t total_seeds = static_cast<std::size_t>(args.num_targets) * args.num_seeds;
  const double avg_us = total_ns / (1e3 * args.repeat);
  std::printf("Targets: %d, seeds/target: %d (total %zu solves)\n",
              args.num_targets, args.num_seeds, total_seeds);
  std::printf("Average kernel execution time: %.3f (us), %.3f Msolves/s\n",
              avg_us, total_seeds / avg_us);
}

/// Checks the device results and prints PASS or FAIL.
inline bool verify(const std::vector<SolveInput>& inputs, int num_seeds,
                   const std::vector<float>& all_candidates, const std::vector<float>& all_scores,
                   const std::vector<float>& q_out) {
  const int num_targets = static_cast<int>(inputs.size());

  // Selection: the output of every target must be exactly its lowest-score candidate, or the
  // measured joints when no candidate improves on them.
  int wrong_selections = 0;
  int reached = 0;
  int reached_first_seed = 0;
  for (int t = 0; t < num_targets; ++t) {
    const SolveInput& input = inputs[t];
    const float* scores = &all_scores[static_cast<std::size_t>(t) * num_seeds];
    const float* candidates = &all_candidates[static_cast<std::size_t>(t) * kJoints * num_seeds];
    const float* out = &q_out[static_cast<std::size_t>(t) * kJoints];
    const int best = static_cast<int>(std::min_element(scores, scores + num_seeds) - scores);
    const bool use_candidate = scores[best] < command_score(input, input.measured_q);
    float first[kJoints];
    bool same = true;
    for (int j = 0; j < kJoints; ++j) {
      const float* joint = &candidates[static_cast<std::size_t>(j) * num_seeds];
      first[j] = joint[0];
      same = same && out[j] == (use_candidate ? joint[best] : input.measured_q[j]);
    }
    if (!same) ++wrong_selections;
    if (reaches_target(input, out)) ++reached;
    if (reaches_target(input, first)) ++reached_first_seed;
  }
  std::printf("Targets reached: %.2f%% (first seed only: %.2f%%)\n",
              100.0 * reached / num_targets, 100.0 * reached_first_seed / num_targets);

  // Solver: compare the best scores with the CPU on targets spread evenly over the batch.
  // Rounding differences grow over the iterations, hence the relative tolerance.
  const int check_targets = std::min(num_targets, 64);
  std::vector<int> check_ids(check_targets);
  std::vector<SolveInput> ref_inputs(check_targets);
  for (int i = 0; i < check_targets; ++i) {
    check_ids[i] = check_targets == 1 ? 0 :
        static_cast<int>(static_cast<long long>(i) * (num_targets - 1) / (check_targets - 1));
    ref_inputs[i] = inputs[check_ids[i]];
  }
  std::vector<float> q_ref;
  solve_reference_cpu(ref_inputs, num_seeds, q_ref);

  int wrong_scores = 0;
  for (int i = 0; i < check_targets; ++i) {
    const float* q_gpu = &q_out[static_cast<std::size_t>(check_ids[i]) * kJoints];
    const float score = command_score(ref_inputs[i], q_gpu);
    const float ref = command_score(ref_inputs[i], &q_ref[i * kJoints]);
    if (!(std::fabs(score - ref) <= 1e-2f * ref + 1e-9f)) ++wrong_scores;
  }
  std::printf("Wrong selections: %d of %d, scores off the reference: %d of %d\n",
              wrong_selections, num_targets, wrong_scores, check_targets);
  // The reference shares the solver code, so also check that the solver works: with this many seeds
  // almost every target is reached (double-precision forward kinematics).
  const bool solved = num_seeds < 1024 || reached >= 0.99 * num_targets;
  const bool ok = wrong_selections == 0 && wrong_scores == 0 && solved;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace inversek7j
