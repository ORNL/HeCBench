/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Verbatim copies of the PDLP functors in NVIDIA cuOpt
//   https://github.com/NVIDIA/cuopt (commit b744068, version 26.12)
// "From" comments name the file, relative to cpp/src, of the code that follows.
// The CUDA, HIP and SYCL versions share this file.
// Please do not edit the definitions. Include support.h, which supplies the
// types they need, before this file.

#ifndef PDLP_FUNCTORS_H
#define PDLP_FUNCTORS_H

namespace cuopt::mathematical_optimization::pdlp {

// From pdlp/halpern_weights.cuh

template <typename i_t, typename f_t>
struct halpern_weight_from_iteration {
  __device__ __forceinline__ f_t operator()(i_t k) const { return f_t(k + 1) / f_t(k + 2); }
};

// From pdlp/primal_projection.cuh

template <typename f_t>
HDI f_t
halpern_blend(f_t reflected, f_t current, f_t initial, f_t weight, f_t reflection_coefficient)
{
  const f_t relaxed =
    reflection_coefficient * reflected + (f_t(1.0) - reflection_coefficient) * current;
  return weight * relaxed + (f_t(1.0) - weight) * initial;
}

template <typename f_t>
struct primal_reflected_projection {
  using f_t2 = typename type_2<f_t>::type;
  primal_reflected_projection(const f_t* scalar,
                              const f_t* halpern_weight,
                              f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t> operator()(
    f_t current_primal, f_t initial_primal, f_t objective, f_t Aty, f_t2 bounds)
  {
    const f_t next         = current_primal - *scalar_ * (objective - Aty);
    const f_t next_clamped = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
    const f_t reflected    = f_t(2.0) * next_clamped - current_primal;
    return {
      reflected,
      halpern_blend(
        reflected, current_primal, initial_primal, *halpern_weight_, reflection_coefficient_)};
  }
  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

// From pdlp/utils.cuh

// Host-side probe vector z ~ Normal(0, 1) that seeds the power iteration
// for sigma_max(A) in compute_initial_step_size (single-GPU) and
// distributed_max_singular_value_squared. Fixed seed (1) so single-GPU and
// multi-GPU runs on the same problem produce bit-identical initial iterates.
template <typename f_t>
inline std::vector<f_t> make_singular_value_probe(std::size_t size)
{
  std::vector<f_t> out(size);
  std::mt19937 gen(1);
  std::normal_distribution<f_t> dist(f_t(0.0), f_t(1.0));
  for (std::size_t i = 0; i < size; ++i)
    out[i] = dist(gen);
  return out;
}

// Elementwise: v := v / *scalar.
template <typename f_t>
struct divide_by_device_scalar_t {
  f_t const* scalar;
  __host__ __device__ f_t operator()(f_t v) const { return v / *scalar; }
};

// Elementwise: q := -*scalar * q + z. Used in the power-iteration residual
// update (single-GPU compute_initial_step_size and multi-GPU
// distributed_max_singular_value_squared).
template <typename f_t>
struct residual_fma_neg_scalar_t {
  f_t const* scalar;
  __host__ __device__ f_t operator()(f_t q, f_t z) const { return -(*scalar) * q + z; }
};

template <typename i_t>
i_t conditional_major(uint64_t total_pdlp_iterations)
{
  uint64_t step                       = 10;
  uint64_t threshold                  = 1000;
  [[maybe_unused]] uint64_t iteration = 0;

  [[maybe_unused]] constexpr uint64_t max_u64 = std::numeric_limits<uint64_t>::max();

  while (total_pdlp_iterations >= threshold) {
    ++iteration;

    cuopt_assert(step <= max_u64 / 10, "Overflow risk in step during conditional_major");
    cuopt_assert(threshold <= max_u64 / 10, "Overflow risk in threshold during conditional_major");

    step *= 10;
    threshold *= 10;
  }
  return step;
}

template <typename f_t>
struct batch_safe_div {
  HDI f_t operator()(f_t a, f_t b)
  {
    cuopt_assert(b != f_t(0), "Division by zero");
    return b != f_t(0) ? a / b : a;
  }
};

template <typename f_t>
struct a_sub_scalar_times_b {
  a_sub_scalar_times_b(const f_t* scalar) : scalar_{scalar} {}
  __device__ __forceinline__ f_t operator()(f_t a, f_t b) { return a - *scalar_ * b; }

  const f_t* scalar_;
};

template <typename f_t>
struct a_divides_sqrt_b_bounded {
  // if b is larger than zero return a / sqrt(b) and otherwise return a
  __device__ __forceinline__ f_t operator()(f_t a, f_t b)
  {
    return b > f_t(0) ? a / raft::sqrt(b) : a;
  }
};

template <typename f_t, typename f_t2>
struct clamp {
  __device__ f_t operator()(f_t value, f_t2 bounds)
  {
    return raft::min<f_t>(raft::max<f_t>(value, get_lower(bounds)), get_upper(bounds));
  }
};

// Used to wrap the problem input around a problem inside the batch
// This is used to iterate over (for example) the objective coefficient when they are the same for
// all climbers Every variable with the same index across problems in the batch should have the same
// bounds This also work if the bound are actually batch wide since the size will be bigger
template <typename f_t>
struct problem_wrapped_iterator {
  problem_wrapped_iterator(const f_t* problem_input, int problem_size)
    : problem_input_(problem_input), problem_size_(problem_size)
  {
  }
  HDI f_t operator()(int id) { return problem_input_[id % problem_size_]; }

  const f_t* problem_input_;
  // TODO use i_t
  int problem_size_;
};

//
template <typename f_t>
static inline auto problem_wrap_container(const rmm::device_uvector<f_t>& in)
{
  return thrust::make_transform_iterator(thrust::make_counting_iterator(0),
                                         problem_wrapped_iterator<f_t>(in.data(), in.size()));
}

// Used when one scalar applies to each contiguous problem block in a batched vector:
// [problem_0 block][problem_1 block]...
template <typename f_t>
struct batch_wrapped_iterator {
  batch_wrapped_iterator(const f_t* problem_input, int problem_size)
    : problem_input_(problem_input), problem_size_(problem_size)
  {
  }
  HDI f_t operator()(int id) { return problem_input_[id / problem_size_]; }

  const f_t* problem_input_;
  // TODO use i_t
  int problem_size_;
};

template <typename f_t>
static inline auto batch_wrapped_container(const rmm::device_uvector<f_t>& in, int problem_size)
{
  return thrust::make_transform_iterator(thrust::make_counting_iterator(0),
                                         batch_wrapped_iterator<f_t>(in.data(), problem_size));
}

template <typename f_t>
struct sqrt_func_t {
  HDI f_t operator()(f_t val) { return raft::sqrt(val); }
};

// Per-element contribution to the sum-of-squares used to form the L2 norm of the RHS.
// Mirrors compute_sum_bounds' main_op: add lower^2 only when finite and lower != upper,
// and add upper^2 when finite.
template <typename f_t>
struct rhs_sum_of_squares_t {
  HDI f_t operator()(const thrust::tuple<f_t, f_t>& t) const
  {
    const f_t lower = thrust::get<0>(t);
    const f_t upper = thrust::get<1>(t);
    f_t sum         = f_t(0);
    if (isfinite(lower) && (lower != upper)) sum += lower * lower;
    if (isfinite(upper)) sum += upper * upper;
    return sum;
  }
};

// Per-element weighted square (used to compute the L2 norm of the weighted
// objective coefficients).
template <typename f_t>
struct weighted_square_op {
  f_t weight;
  HDI f_t operator()(f_t v) const { return v * v * weight; }
};

// Convert a squared L2 norm to its bound/objective rescaling scalar,
// 1 / (sqrt(sum) + 1).
template <typename f_t>
struct rescaling_from_squared_norm_op {
  HDI f_t operator()(f_t sum) const { return f_t(1.0) / (cuda::std::sqrt(sum) + f_t(1.0)); }
};

template <typename f_t, typename f_t2>
struct divide_check_zero {
  __device__ f_t2 operator()(f_t2 bounds, f_t value)
  {
    if (value == f_t{0}) {
      return f_t2{0, 0};
    } else {
      return f_t2{get_lower(bounds) / value, get_upper(bounds) / value};
    }
  }
};

// From pdlp/initial_scaling_strategy/initial_scaling.cu

template <typename f_t>
struct a_times_exp_clamped_b {
  a_times_exp_clamped_b(f_t clamp_bound) : clamp_bound_(clamp_bound) {}
  HDI f_t operator()(f_t a, f_t b)
  {
    f_t clamped = raft::min<f_t>(raft::max<f_t>(b, -clamp_bound_), clamp_bound_);
    return a * raft::exp(clamped);
  }
  f_t clamp_bound_;
};

// From pdlp/pdhg.cu

template <typename f_t>
struct primal_reflected_major_projection {
  using f_t2 = typename type_2<f_t>::type;
  primal_reflected_major_projection(const f_t* scalar,
                                    const f_t* halpern_weight,
                                    f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t, f_t, f_t> operator()(
    f_t current_primal, f_t initial_primal, f_t objective, f_t Aty, f_t2 bounds)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const f_t next         = current_primal - *scalar_ * (objective - Aty);
    const f_t next_clamped = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
    const f_t reflected    = f_t(2.0) * next_clamped - current_primal;
    return {
      next_clamped,
      (next_clamped - next) / *scalar_,
      reflected,
      halpern_blend(
        reflected, current_primal, initial_primal, *halpern_weight_, reflection_coefficient_)};
  }
  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

template <typename f_t>
struct dual_reflected_major_projection {
  dual_reflected_major_projection(const f_t* scalar,
                                  const f_t* halpern_weight,
                                  f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t, f_t> operator()(
    f_t current_dual, f_t initial_dual, f_t Ax, f_t lower_bound, f_t upper_bounds)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const f_t tmp       = current_dual / *scalar_ - Ax;
    const f_t tmp_proj  = raft::max<f_t>(-upper_bounds, raft::min<f_t>(tmp, -lower_bound));
    const f_t next_dual = (tmp - tmp_proj) * *scalar_;
    const f_t reflected = f_t(2.0) * next_dual - current_dual;
    return {next_dual,
            reflected,
            halpern_blend(
              reflected, current_dual, initial_dual, *halpern_weight_, reflection_coefficient_)};
  }

  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

template <typename f_t>
struct dual_reflected_projection {
  dual_reflected_projection(const f_t* scalar,
                            const f_t* halpern_weight,
                            f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t> operator()(
    f_t current_dual, f_t initial_dual, f_t Ax, f_t lower_bound, f_t upper_bounds)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const f_t tmp       = current_dual / *scalar_ - Ax;
    const f_t tmp_proj  = raft::max<f_t>(-upper_bounds, raft::min<f_t>(tmp, -lower_bound));
    const f_t next_dual = (tmp - tmp_proj) * *scalar_;
    const f_t reflected = f_t(2.0) * next_dual - current_dual;
    return {reflected,
            halpern_blend(
              reflected, current_dual, initial_dual, *halpern_weight_, reflection_coefficient_)};
  }

  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

// From pdlp/pdlp.cu

template <typename f_t>
HDI void fixed_error_computation(const f_t norm_squared_delta_primal,
                                 const f_t norm_squared_delta_dual,
                                 const f_t primal_weight,
                                 const f_t step_size,
                                 const f_t interaction,
                                 f_t* fixed_point_error)
{
  cuopt_assert(!isnan(norm_squared_delta_primal), "norm_squared_delta_primal must not be NaN");
  cuopt_assert(!isnan(norm_squared_delta_dual), "norm_squared_delta_dual must not be NaN");
  cuopt_assert(!isnan(primal_weight), "primal_weight must not be NaN");
  cuopt_assert(!isnan(step_size), "step_size must not be NaN");
  cuopt_assert(!isnan(interaction), "interaction must not be NaN");
  cuopt_assert(norm_squared_delta_primal >= f_t(0.0), "norm_squared_delta_primal must be >= 0");
  cuopt_assert(norm_squared_delta_dual >= f_t(0.0), "norm_squared_delta_dual must be >= 0");
  cuopt_assert(primal_weight > f_t(0.0), "primal_weight must be > 0");
  cuopt_assert(step_size > f_t(0.0), "step_size must be > 0");

  const f_t movement =
    norm_squared_delta_primal * primal_weight + norm_squared_delta_dual / primal_weight;
  const f_t computed_interaction = f_t(2.0) * interaction * step_size;

  // Clamp to 0 to avoid NaN
  *fixed_point_error = cuda::std::sqrt(cuda::std::max(f_t(0.0), movement + computed_interaction));

  PDLP_DEBUG_DEVICE_LOG("movement %lf\n", movement);
  PDLP_DEBUG_DEVICE_LOG("interaction %lf\n", interaction);
  PDLP_DEBUG_DEVICE_LOG("state->fixed_point_error %lf\n", *fixed_point_error);
}

// From pdlp/restart_strategy/pdlp_restart_strategy.cu

template <typename f_t>
HDI void cupdlpx_new_primal_weight_computation(const f_t primal_distance,
                                               const f_t dual_distance,
                                               const f_t relative_l2_dual_residual_value,
                                               const f_t relative_l2_primal_residual_value,
                                               const f_t step_size,
                                               f_t* primal_weight_error_sum,
                                               f_t* primal_weight_last_error,
                                               f_t* primal_weight,
                                               f_t* best_primal_weight,
                                               f_t* new_primal_step_size,
                                               f_t* new_dual_step_size,
                                               f_t* best_primal_dual_residual_gap,
                                               const f_t restart_k_p,
                                               const f_t restart_k_i,
                                               const f_t restart_k_d,
                                               const f_t restart_i_smooth)
{
  const f_t l2_primal_distance = cuda::std::sqrt(primal_distance);
  const f_t l2_dual_distance   = cuda::std::sqrt(dual_distance);

  PDLP_DEBUG_DEVICE_LOG(
    "l2 primal distance: %lf l2 dual distance %lf\n", l2_primal_distance, l2_dual_distance);
  PDLP_DEBUG_DEVICE_LOG("relative L2 primal residual %lf relative L2 dual residual %lf\n",
                        relative_l2_primal_residual_value,
                        relative_l2_dual_residual_value);

  const f_t ratio_infeas = (relative_l2_primal_residual_value == f_t(0.0))
                             ? std::numeric_limits<f_t>::infinity()
                             : relative_l2_dual_residual_value / relative_l2_primal_residual_value;

  if (l2_primal_distance > f_t(1e-16) && l2_dual_distance > f_t(1e-16) &&
      l2_primal_distance < f_t(1e12) && l2_dual_distance < f_t(1e12) && ratio_infeas > f_t(1e-8) &&
      ratio_infeas < f_t(1e8)) {
    PDLP_DEBUG_DEVICE_LOG("Compute new primal weight\n");
    const f_t current_primal_weight = *primal_weight;
    const f_t error = cuda::std::log(l2_dual_distance) - cuda::std::log(l2_primal_distance) -
                      cuda::std::log(current_primal_weight);
    const f_t new_primal_weight_error_sum_value =
      *primal_weight_error_sum * restart_i_smooth + error;
    *primal_weight_error_sum = new_primal_weight_error_sum_value;
    const f_t delta_error    = error - *primal_weight_last_error;
    const f_t computed_new_primal_weight =
      cuda::std::exp(restart_k_p * error + restart_k_i * new_primal_weight_error_sum_value +
                     restart_k_d * delta_error) *
      current_primal_weight;
    *primal_weight            = computed_new_primal_weight;
    *primal_weight_last_error = error;
    *new_primal_step_size     = step_size / computed_new_primal_weight;
    *new_dual_step_size       = step_size * computed_new_primal_weight;
  } else {
    PDLP_DEBUG_DEVICE_LOG("Setting new primal weight to best primal weight\n");
    const f_t best_primal_weight_value = *best_primal_weight;
    *primal_weight                     = best_primal_weight_value;
    *primal_weight_error_sum           = f_t(0.0);
    *primal_weight_last_error          = f_t(0.0);
    *new_primal_step_size              = step_size / best_primal_weight_value;
    *new_dual_step_size                = step_size * best_primal_weight_value;
  }

  const f_t primal_dual_residual_gap = cuda::std::abs(cuda::std::log10(ratio_infeas));
  if (primal_dual_residual_gap < *best_primal_dual_residual_gap) {
    *best_primal_dual_residual_gap = primal_dual_residual_gap;
    *best_primal_weight            = *primal_weight;
  }

  PDLP_DEBUG_DEVICE_LOG("New primal weight %lf\n", *primal_weight);
  PDLP_DEBUG_DEVICE_LOG("New best_primal_weight %lf\n", *best_primal_weight);
  PDLP_DEBUG_DEVICE_LOG("New primal_weight_error_sum_ %lf\n", *primal_weight_error_sum);
  PDLP_DEBUG_DEVICE_LOG("New primal_weight_last_error_ %lf\n", *primal_weight_last_error);
  PDLP_DEBUG_DEVICE_LOG("New best_primal_dual_residual_gap_ %lf\n", *best_primal_dual_residual_gap);
}

// From pdlp/termination_strategy/convergence_information.cu

template <typename f_t>
HDI f_t finite_or_zero(f_t in)
{
  return isfinite(in) ? in : f_t(0.0);
}

}  // namespace cuopt::mathematical_optimization::pdlp

#endif
