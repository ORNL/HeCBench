/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RCB_HD __host__ __device__
#else
#define RCB_HD
#endif

namespace inversek7j {

inline constexpr int kJoints = 7;
// Upstream refines a small step near the measured joints (4 iterations, seeds within 0.08 rad,
// joints within 0.12 rad, continuity weight 1e-4). This benchmark searches the full joint range
// instead, so most seeds end in a local minimum or run out of iterations.
inline constexpr int kIterations = 16;
inline constexpr float kOrientationWeight = 0.01f;
// Small enough that nearness only ranks solutions which reach the target.
inline constexpr float kContinuityWeight = 1e-8f;

// Score of an invalid candidate. Finite, because fast floating-point modes ignore infinities.
inline constexpr float kInvalidScore = FLT_MAX;

inline constexpr std::array<double, kJoints> kMinPositionRad = {
    -2.967, -2.094, -2.967, -2.094, -2.967, -2.094, -3.054};
inline constexpr std::array<double, kJoints> kMaxPositionRad = {
    2.967, 2.094, 2.967, 2.094, 2.967, 2.094, 3.054};

namespace detail {

// Every version calls the same C math functions, in single precision on the device.
RCB_HD inline float kin_sin(float v) { return sinf(v); }
RCB_HD inline double kin_sin(double v) { return sin(v); }
RCB_HD inline float kin_cos(float v) { return cosf(v); }
RCB_HD inline double kin_cos(double v) { return cos(v); }
RCB_HD inline float kin_sqrt(float v) { return sqrtf(v); }
RCB_HD inline double kin_sqrt(double v) { return sqrt(v); }

template <typename T>
RCB_HD inline T kin_clamp(T value, T low, T high) {
  if (value < low) return low;
  if (value > high) return high;
  return value;
}

}  // namespace detail

/// Host/device 4x4 homogeneous transform stored in row-major order.
template <typename T>
struct Mat4T {
  T m[16];

  RCB_HD T& operator[](int index) { return m[index]; }
  RCB_HD const T& operator[](int index) const { return m[index]; }
};

template <typename T>
RCB_HD inline Mat4T<T> mat4_identity_of() {
  return Mat4T<T>{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
}

template <typename T>
RCB_HD inline Mat4T<T> mat4_mul(const Mat4T<T>& a, const Mat4T<T>& b) {
  Mat4T<T> r{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      T s = static_cast<T>(0);
      for (int k = 0; k < 4; ++k) {
        s += a[i * 4 + k] * b[k * 4 + j];
      }
      r[i * 4 + j] = s;
    }
  }
  return r;
}

template <typename T>
RCB_HD inline Mat4T<T> dh_transform(T theta, T d, T a, T alpha) {
  const T ct = detail::kin_cos(theta);
  const T st = detail::kin_sin(theta);
  const T ca = detail::kin_cos(alpha);
  const T sa = detail::kin_sin(alpha);
  return Mat4T<T>{
      {ct, -st * ca, st * sa, a * ct,
       st,  ct * ca, -ct * sa, a * st,
       0,   sa,       ca,      d,
       0,   0,        0,       1}};
}

/// KUKA LBR iiwa 7 R800 forward-kinematics and fixed-step DLS IK model.
template <typename T>
class ArmModelT {
 public:
  static constexpr int N = kJoints;

  // Always inlined: the expanded joint chain is large enough that some compilers would otherwise
  // make it a function call.
  __attribute__((always_inline)) RCB_HD void forward(const T* q, Mat4T<T>& ee,
                                                     Mat4T<T> (&frames)[N + 1]) const {
    frames[0] = mat4_identity_of<T>();
    forward_joints(q, frames, std::make_integer_sequence<int, N>{});
    ee = frames[N];
  }

  RCB_HD void jacobian(const Mat4T<T> (&frames)[N + 1], const Mat4T<T>& ee, T* J) const {
    const T pe[3] = {ee[3], ee[7], ee[11]};
    for (int i = 0; i < N; ++i) {
      const Mat4T<T>& f = frames[i];
      const T z[3] = {f[2], f[6], f[10]};
      const T p[3] = {f[3], f[7], f[11]};
      const T r[3] = {pe[0] - p[0], pe[1] - p[1], pe[2] - p[2]};
      J[0 * N + i] = z[1] * r[2] - z[2] * r[1];
      J[1 * N + i] = z[2] * r[0] - z[0] * r[2];
      J[2 * N + i] = z[0] * r[1] - z[1] * r[0];
      J[3 * N + i] = z[0];
      J[4 * N + i] = z[1];
      J[5 * N + i] = z[2];
    }
  }

  RCB_HD void ik_step(T* q, const T target_p[3], const T target_R[9],
                      int iterations = kIterations,
                      T lambda = static_cast<T>(0.05),
                      T max_dq = static_cast<T>(0.1)) const {
    for (int it = 0; it < iterations; ++it) {
      Mat4T<T> ee{};
      Mat4T<T> frames[N + 1];
      forward(q, ee, frames);

      T e[6];
      e[0] = target_p[0] - ee[3];
      e[1] = target_p[1] - ee[7];
      e[2] = target_p[2] - ee[11];
      orientation_error(ee, target_R, &e[3]);

      T J[6 * N];
      jacobian(frames, ee, J);

      T A[6][6];
      form_damped_system(J, lambda, A);
      T y[6];
      if (!chol_solve6(A, e, y)) {
        return;
      }
      apply_joint_update(q, J, y, max_dq);
    }
  }

 private:
  static constexpr T kHalfPi = static_cast<T>(1.57079632679489661923);

  T d_[N] = {static_cast<T>(0.34), static_cast<T>(0.0), static_cast<T>(0.40),
             static_cast<T>(0.0),  static_cast<T>(0.40), static_cast<T>(0.0),
             static_cast<T>(0.126)};
  T a_[N] = {static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0),
             static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0),
             static_cast<T>(0.0)};
  T alpha_[N] = {-kHalfPi, kHalfPi, kHalfPi, -kHalfPi, -kHalfPi, kHalfPi, static_cast<T>(0.0)};

  // Unrolls the joint chain at compile time with a C++17 fold expression rather than a loop or
  // #pragma unroll (which is non-portable and may be ignored). Compile-time indices let the
  // compiler keep the joint frames in registers instead of local/stack memory.
  template <int... I>
  __attribute__((always_inline)) RCB_HD void forward_joints(
      const T* q, Mat4T<T> (&frames)[N + 1], std::integer_sequence<int, I...>) const {
    ((frames[I + 1] = mat4_mul<T>(frames[I], dh_transform<T>(q[I], d_[I], a_[I], alpha_[I]))),
     ...);
  }

  RCB_HD static void orientation_error(const Mat4T<T>& ee, const T Rd[9], T* eo) {
    eo[0] = eo[1] = eo[2] = static_cast<T>(0);
    for (int c = 0; c < 3; ++c) {
      const T rc[3] = {ee[0 * 4 + c], ee[1 * 4 + c], ee[2 * 4 + c]};
      const T rd[3] = {Rd[0 * 3 + c], Rd[1 * 3 + c], Rd[2 * 3 + c]};
      eo[0] += static_cast<T>(0.5) * (rc[1] * rd[2] - rc[2] * rd[1]);
      eo[1] += static_cast<T>(0.5) * (rc[2] * rd[0] - rc[0] * rd[2]);
      eo[2] += static_cast<T>(0.5) * (rc[0] * rd[1] - rc[1] * rd[0]);
    }
  }

  RCB_HD static void form_damped_system(const T* jacobian, T lambda, T (&system)[6][6]) {
    for (int row = 0; row < 6; ++row) {
      for (int column = 0; column < 6; ++column) {
        T sum = static_cast<T>(0);
        for (int joint = 0; joint < N; ++joint) {
          sum += jacobian[row * N + joint] * jacobian[column * N + joint];
        }
        system[row][column] = sum + (row == column ? lambda * lambda : static_cast<T>(0));
      }
    }
  }

  RCB_HD static void apply_joint_update(T* q, const T* jacobian, const T* solution, T max_delta) {
    for (int joint = 0; joint < N; ++joint) {
      T delta = static_cast<T>(0);
      for (int row = 0; row < 6; ++row) {
        delta += jacobian[row * N + joint] * solution[row];
      }
      q[joint] += detail::kin_clamp(delta, -max_delta, max_delta);
    }
  }

  // Unrolls the 6x6 Cholesky factorization and triangular solves at compile time with C++17 fold
  // expressions rather than loops or #pragma unroll, so every index is a compile-time constant
  // and compilers can keep the factor matrix L in registers instead of local/stack memory.
  template <int Count>
  using Indices = std::make_integer_sequence<int, Count>;

  template <int Row, int Column, int... K>
  __attribute__((always_inline)) RCB_HD static bool factor_entry(
      const T (&A)[6][6], T (&L)[6][6], std::integer_sequence<int, K...>) {
    T sum = A[Row][Column];
    ((sum -= L[Row][K] * L[Column][K]), ...);
    if constexpr (Row == Column) {
      if (sum <= static_cast<T>(0)) return false;
      L[Row][Column] = detail::kin_sqrt(sum);
    } else {
      L[Row][Column] = sum / L[Column][Column];
    }
    return true;
  }

  template <int Row, int... Column>
  __attribute__((always_inline)) RCB_HD static bool factor_row(
      const T (&A)[6][6], T (&L)[6][6], std::integer_sequence<int, Column...>) {
    return (factor_entry<Row, Column>(A, L, Indices<Column>{}) && ...);
  }

  template <int... Row>
  __attribute__((always_inline)) RCB_HD static bool factor(
      const T (&A)[6][6], T (&L)[6][6], std::integer_sequence<int, Row...>) {
    return (factor_row<Row>(A, L, Indices<Row + 1>{}) && ...);
  }

  // Solves row Row of L y = b.
  template <int Row, int... K>
  __attribute__((always_inline)) RCB_HD static void forward_row(
      const T (&L)[6][6], const T (&b)[6], T (&y)[6], std::integer_sequence<int, K...>) {
    T sum = b[Row];
    ((sum -= L[Row][K] * y[K]), ...);
    y[Row] = sum / L[Row][Row];
  }

  // Solves row Row of L^T x = y.
  template <int Row, int... K>
  __attribute__((always_inline)) RCB_HD static void backward_row(
      const T (&L)[6][6], const T (&y)[6], T (&x)[6], std::integer_sequence<int, K...>) {
    T sum = y[Row];
    ((sum -= L[Row + 1 + K][Row] * x[Row + 1 + K]), ...);
    x[Row] = sum / L[Row][Row];
  }

  template <int... Row>
  __attribute__((always_inline)) RCB_HD static void substitute(
      const T (&L)[6][6], const T (&b)[6], T (&x)[6], std::integer_sequence<int, Row...>) {
    T y[6];
    (forward_row<Row>(L, b, y, Indices<Row>{}), ...);
    (backward_row<5 - Row>(L, y, x, Indices<Row>{}), ...);
  }

  RCB_HD static bool chol_solve6(const T (&A)[6][6], const T (&b)[6], T (&x)[6]) {
    T L[6][6] = {};
    if (!factor(A, L, Indices<6>{})) return false;
    substitute(L, b, x, Indices<6>{});
    return true;
  }
};

struct SolveInput {
  float measured_q[kJoints];
  float target_p[3];
  float target_R[9];
  float lower[kJoints];
  float upper[kJoints];
};

inline SolveInput make_solve_input(const double* measured_q, const double* target_p,
                                   const double* target_R) {
  SolveInput input{};
  for (int j = 0; j < kJoints; ++j) {
    input.measured_q[j] = static_cast<float>(measured_q[j]);
    // Round inward so that the float limits stay within the double limits.
    input.lower[j] = static_cast<float>(kMinPositionRad[j]);
    input.upper[j] = static_cast<float>(kMaxPositionRad[j]);
    if (input.lower[j] < kMinPositionRad[j]) {
      input.lower[j] = std::nextafter(input.lower[j], 0.0f);
    }
    if (input.upper[j] > kMaxPositionRad[j]) {
      input.upper[j] = std::nextafter(input.upper[j], 0.0f);
    }
  }
  for (int i = 0; i < 3; ++i) input.target_p[i] = static_cast<float>(target_p[i]);
  for (int i = 0; i < 9; ++i) input.target_R[i] = static_cast<float>(target_R[i]);
  return input;
}

/// Initial joint value: seed 0 starts at the measured joints, others anywhere within the limits.
RCB_HD inline float seed_joint(const SolveInput& input, int seed, int joint) {
  if (seed == 0) return input.measured_q[joint];
  auto bits = static_cast<std::uint32_t>(seed) * kJoints + joint;
  bits ^= bits >> 16;
  bits *= 0x7feb352du;
  bits ^= bits >> 15;
  bits *= 0x846ca68bu;
  bits ^= bits >> 16;
  const float unit = static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
  return input.lower[joint] + unit * (input.upper[joint] - input.lower[joint]);
}

RCB_HD inline float command_score(const SolveInput& input, const float* q) {
  float continuity = 0.0f;
  for (int j = 0; j < kJoints; ++j) {
    if (!(q[j] >= input.lower[j] && q[j] <= input.upper[j])) {
      return kInvalidScore;
    }
    const float delta = q[j] - input.measured_q[j];
    continuity += delta * delta;
  }
  const ArmModelT<float> model;
  Mat4T<float> ee{};
  Mat4T<float> frames[kJoints + 1]{};
  model.forward(q, ee, frames);
  float position = 0.0f;
  float rotation = 0.0f;
  for (int row = 0; row < 3; ++row) {
    const float delta = ee[row * 4 + 3] - input.target_p[row];
    position += delta * delta;
    for (int col = 0; col < 3; ++col) {
      const float dr = ee[row * 4 + col] - input.target_R[row * 3 + col];
      rotation += dr * dr;
    }
  }
  const float score =
      position + kOrientationWeight * 0.5f * rotation + kContinuityWeight * continuity;
  return score >= 0.0f ? score : kInvalidScore;
}

RCB_HD inline float solve_candidate(const SolveInput& input, int seed, float* q) {
  for (int j = 0; j < kJoints; ++j) {
    q[j] = detail::kin_clamp(seed_joint(input, seed, j),
                             input.lower[j], input.upper[j]);
  }
  const ArmModelT<float> model;
  model.ik_step(q, input.target_p, input.target_R, kIterations);
  for (int j = 0; j < kJoints; ++j) {
    q[j] = detail::kin_clamp(q[j], input.lower[j], input.upper[j]);
  }
  return command_score(input, q);
}

/// Solves one (target, seed) candidate. The joints of a target are stored one joint after another.
RCB_HD inline void evaluate_candidate(const SolveInput* inputs, float* candidates, float* scores,
                                      int num_seeds, int target, int seed) {
  float q[kJoints];
  const std::size_t score_base = static_cast<std::size_t>(target) * num_seeds;
  scores[score_base + seed] = solve_candidate(inputs[target], seed, q);
  for (int j = 0; j < kJoints; ++j) {
    candidates[score_base * kJoints + static_cast<std::size_t>(j) * num_seeds + seed] = q[j];
  }
}

/// Writes the best candidate of a target, or the measured joints when it is no improvement.
RCB_HD inline void write_selected(const SolveInput* inputs, const float* candidates, float* q_out,
                                  int num_seeds, int target, int best_seed, float best_score) {
  const SolveInput& input = inputs[target];
  float hold[kJoints];
  for (int j = 0; j < kJoints; ++j) {
    hold[j] = detail::kin_clamp(input.measured_q[j], input.lower[j], input.upper[j]);
  }
  const bool use_candidate = best_seed < num_seeds && best_score < command_score(input, hold);
  const std::size_t base = static_cast<std::size_t>(target) * kJoints;
  for (int j = 0; j < kJoints; ++j) {
    q_out[base + j] = use_candidate
        ? candidates[base * num_seeds + static_cast<std::size_t>(j) * num_seeds + best_seed]
        : hold[j];
  }
}

/// Whether the joints reach the target within 1 mm and about 0.01 rad (double precision).
inline bool reaches_target(const SolveInput& input, const float* q) {
  double qd[kJoints];
  for (int j = 0; j < kJoints; ++j) qd[j] = q[j];
  const ArmModelT<double> model;
  Mat4T<double> ee{};
  Mat4T<double> frames[kJoints + 1]{};
  model.forward(qd, ee, frames);
  double position = 0.0, rotation = 0.0;
  for (int row = 0; row < 3; ++row) {
    const double delta = ee[row * 4 + 3] - input.target_p[row];
    position += delta * delta;
    for (int col = 0; col < 3; ++col) {
      const double dr = ee[row * 4 + col] - input.target_R[row * 3 + col];
      rotation += dr * dr;
    }
  }
  return position < 1e-6 && 0.5 * rotation < 1e-4;
}

}  // namespace inversek7j
