/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Verbatim copies of the PDLP kernels in NVIDIA cuOpt
//   https://github.com/NVIDIA/cuopt (commit b744068, version 26.12)
// "From" comments name the file, relative to cpp/src, of the code that follows.
// The CUDA and HIP versions share this file. The printing of the verbose mode is
// left out of check_termination_criteria_kernel.
// Please do not edit the definitions. Include support.h, which supplies the
// types they need, before this file.

#ifndef PDLP_KERNELS_H
#define PDLP_KERNELS_H

namespace cuopt::mathematical_optimization::pdlp {

// From pdlp/utils.cuh

template <typename f_t, int BLOCK_SIZE>
DI f_t deterministic_block_reduce(raft::device_span<f_t> shared, f_t val)
{
  cuopt_assert(shared.size() >= BLOCK_SIZE / raft::WarpSize,
               "Not enough shared to do a warp reduce");

  const int lane = threadIdx.x % raft::WarpSize;
  const int wid  = threadIdx.x / raft::WarpSize;

  val = raft::warpReduce(val);  // Each warp performs partial reduction

  if (lane == 0) shared[wid] = val;  // Write reduced value to shared memory

  __syncthreads();  // Wait for all partial reductions

  // read from shared memory only if that warp existed
  val = (threadIdx.x < BLOCK_SIZE / raft::WarpSize) ? shared[lane] : f_t(0);

  if (wid == 0) val = raft::warpReduce(val);  // Final reduce within first warp

  return val;
}

// From pdlp/initial_scaling_strategy/initial_scaling.cu

// Row inf-norm of the scaled matrix, over the row-major matrix
template <typename i_t, typename f_t>
__global__ void inf_norm_row_kernel(
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view)
{
  for (int row = blockIdx.x; row < op_problem.n_constraints; row += gridDim.x) {
    i_t row_offset              = op_problem.offsets[row];
    i_t nnz_in_row              = op_problem.offsets[row + 1] - row_offset;
    f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];
    for (int j = threadIdx.x; j < nnz_in_row; j += blockDim.x) {
      i_t col                   = op_problem.variables[row_offset + j];
      f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
      f_t scaled_val =
        (op_problem.coefficients[row_offset + j] * constraint_scale_factor) * variable_scale_factor;
      f_t abs_val = raft::abs(scaled_val);
      if (abs_val > initial_scaling_view.iteration_constraint_matrix_scaling[row]) {
        raft::myAtomicMax(&initial_scaling_view.iteration_constraint_matrix_scaling[row], abs_val);
      }
    }
  }
}

// Column inf-norm of the scaled matrix, over the column major matrix
template <typename i_t, typename f_t>
__global__ void inf_norm_col_kernel(
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  const f_t* A_T,
  const i_t* A_T_offsets,
  const i_t* A_T_indices)
{
  for (int col = blockIdx.x; col < op_problem.n_variables; col += gridDim.x) {
    i_t col_offset            = A_T_offsets[col];
    i_t nnz_in_col            = A_T_offsets[col + 1] - col_offset;
    f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
    for (int j = threadIdx.x; j < nnz_in_col; j += blockDim.x) {
      i_t row                     = A_T_indices[col_offset + j];
      f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];
      f_t scaled_val = (A_T[col_offset + j] * constraint_scale_factor) * variable_scale_factor;
      f_t abs_val    = raft::abs(scaled_val);
      if (abs_val > initial_scaling_view.iteration_variable_scaling[col]) {
        raft::myAtomicMax(&initial_scaling_view.iteration_variable_scaling[col], abs_val);
      }
    }
  }
}

template <typename i_t, typename f_t, int BLOCK_SIZE>
__global__ void pock_chambolle_scaling_kernel_row(
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  f_t alpha,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view)
{
  cuopt_assert(op_problem.n_constraints == gridDim.x,
               "Grid size should be equal to number of constraints");

  __shared__ f_t shared[BLOCK_SIZE / raft::WarpSize];
  auto accumlated_row_value = raft::device_span<f_t>{shared, BLOCK_SIZE / raft::WarpSize};
  f_t accumulated_value     = f_t(0);

  int row                     = blockIdx.x;
  i_t row_offset              = op_problem.offsets[row];
  i_t nnz_in_row              = op_problem.offsets[row + 1] - row_offset;
  f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];

  for (int j = threadIdx.x; j < nnz_in_row; j += blockDim.x) {
    i_t col                   = op_problem.variables[row_offset + j];
    f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
    f_t scaled_val =
      (op_problem.coefficients[row_offset + j] * constraint_scale_factor) * variable_scale_factor;
    f_t abs_val = raft::abs(scaled_val);

    // row part
    f_t row_val = raft::pow(abs_val, alpha);
    accumulated_value += row_val;
  }

  accumulated_value =
    deterministic_block_reduce<f_t, BLOCK_SIZE>(accumlated_row_value, accumulated_value);

  if (threadIdx.x == 0)
    initial_scaling_view.iteration_constraint_matrix_scaling[row] = accumulated_value;
}

// All block browse through all the matrix but each block handle one column index
// This is to avoid multiple atomic between blocks and having indeterminism
template <typename i_t, typename f_t, int BLOCK_SIZE>
__global__ void pock_chambolle_scaling_kernel_col(
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  f_t alpha,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  const f_t* A_T,
  const i_t* A_T_offsets,
  const i_t* A_T_indices)
{
  cuopt_assert(op_problem.n_variables == gridDim.x,
               "Grid size should be equal to number of variables");

  __shared__ f_t shared[BLOCK_SIZE / raft::WarpSize];
  auto accumlated_col_value = raft::device_span<f_t>{shared, BLOCK_SIZE / raft::WarpSize};
  f_t accumulated_value     = f_t(0);

  int col                   = blockIdx.x;
  i_t col_offset            = A_T_offsets[col];
  i_t nnz_in_col            = A_T_offsets[col + 1] - col_offset;
  f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];

  for (int j = threadIdx.x; j < nnz_in_col; j += blockDim.x) {
    i_t row                     = A_T_indices[col_offset + j];
    f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];
    f_t scaled_val = (A_T[col_offset + j] * constraint_scale_factor) * variable_scale_factor;
    f_t abs_val    = raft::abs(scaled_val);

    // col part
    // Add max with abs val in objective_matrix here for QP for cols
    f_t col_val = raft::pow(abs_val, f_t(2) - alpha);
    accumulated_value += col_val;
  }

  accumulated_value =
    deterministic_block_reduce<f_t, BLOCK_SIZE>(accumlated_col_value, accumulated_value);

  if (threadIdx.x == 0) initial_scaling_view.iteration_variable_scaling[col] = accumulated_value;
}

// One row of Curtis-Reid's log-domain least-squares fit (see curtis_reid_scaling() below
// for the full description and references): row_log_scale[row] = mean over row's nonzeros
// of (-log|a_ij| - col_log_scale[col]). One block per row (like
// pock_chambolle_scaling_kernel_row), deterministic block-reduce, no atomics. Reads the
// coefficient as-if-already-scaled by whatever cumulative row/column scale exists so far
// (matching inf_norm_row_kernel/pock_chambolle_scaling_kernel_row's convention) -- although
// Curtis-Reid always runs first in the current fixed sequence (cummulative_* still all-1
// at that point), this keeps the fit correct if that ever changes.
template <typename i_t, typename f_t, int BLOCK_SIZE>
__global__ void curtis_reid_row_kernel(const typename mip::problem_t<i_t, f_t>::view_t op_problem,
                                       const f_t* cummulative_constraint_matrix_scaling,
                                       const f_t* cummulative_variable_scaling,
                                       const f_t* col_log_scale,
                                       f_t* row_log_scale)
{
  __shared__ f_t shared[BLOCK_SIZE / raft::WarpSize];
  auto shared_span      = raft::device_span<f_t>{shared, BLOCK_SIZE / raft::WarpSize};
  f_t accumulated_value = f_t(0);

  int row        = blockIdx.x;
  i_t row_offset = op_problem.offsets[row];
  i_t nnz_in_row = op_problem.offsets[row + 1] - row_offset;
  f_t row_scale  = cummulative_constraint_matrix_scaling[row];

  for (int j = threadIdx.x; j < nnz_in_row; j += blockDim.x) {
    i_t col     = op_problem.variables[row_offset + j];
    f_t abs_val = raft::max<f_t>(raft::abs(op_problem.coefficients[row_offset + j] * row_scale *
                                           cummulative_variable_scaling[col]),
                                 std::numeric_limits<f_t>::min());
    accumulated_value += -raft::log(abs_val) - col_log_scale[col];
  }

  accumulated_value = deterministic_block_reduce<f_t, BLOCK_SIZE>(shared_span, accumulated_value);

  if (threadIdx.x == 0) {
    row_log_scale[row] = nnz_in_row > 0 ? accumulated_value / static_cast<f_t>(nnz_in_row) : f_t(0);
  }
}

// Column analogue of curtis_reid_row_kernel, over the transposed matrix (mirrors
// pock_chambolle_scaling_kernel_col).
template <typename i_t, typename f_t, int BLOCK_SIZE>
__global__ void curtis_reid_col_kernel(i_t n_variables,
                                       const f_t* A_T,
                                       const i_t* A_T_offsets,
                                       const i_t* A_T_indices,
                                       const f_t* cummulative_constraint_matrix_scaling,
                                       const f_t* cummulative_variable_scaling,
                                       const f_t* row_log_scale,
                                       f_t* col_log_scale)
{
  __shared__ f_t shared[BLOCK_SIZE / raft::WarpSize];
  auto shared_span      = raft::device_span<f_t>{shared, BLOCK_SIZE / raft::WarpSize};
  f_t accumulated_value = f_t(0);

  int col        = blockIdx.x;
  i_t col_offset = A_T_offsets[col];
  i_t nnz_in_col = A_T_offsets[col + 1] - col_offset;
  f_t col_scale  = cummulative_variable_scaling[col];

  for (int j = threadIdx.x; j < nnz_in_col; j += blockDim.x) {
    i_t row     = A_T_indices[col_offset + j];
    f_t abs_val = raft::max<f_t>(
      raft::abs(A_T[col_offset + j] * col_scale * cummulative_constraint_matrix_scaling[row]),
      std::numeric_limits<f_t>::min());
    accumulated_value += -raft::log(abs_val) - row_log_scale[row];
  }

  accumulated_value = deterministic_block_reduce<f_t, BLOCK_SIZE>(shared_span, accumulated_value);

  if (threadIdx.x == 0) {
    col_log_scale[col] = nnz_in_col > 0 ? accumulated_value / static_cast<f_t>(nnz_in_col) : f_t(0);
  }
}

template <typename i_t, typename f_t>
__global__ void scale_problem_kernel(
  const typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem)
{
  for (int row = blockIdx.x; row < op_problem.n_constraints; row += gridDim.x) {
    i_t row_offset              = op_problem.offsets[row];
    i_t nnz_in_row              = op_problem.offsets[row + 1] - row_offset;
    f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];

    for (int j = threadIdx.x; j < nnz_in_row; j += blockDim.x) {
      i_t col                   = op_problem.variables[row_offset + j];
      f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
      op_problem.coefficients[row_offset + j] =
        op_problem.coefficients[row_offset + j] * constraint_scale_factor * variable_scale_factor;
    }
  }
}

template <typename i_t, typename f_t>
__global__ void scale_transposed_problem_kernel(
  const typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  f_t* A_T,
  i_t* A_T_offsets,
  i_t* A_T_indices)
{
  for (int row = blockIdx.x; row < initial_scaling_view.primal_size; row += gridDim.x) {
    i_t row_offset              = A_T_offsets[row];
    i_t nnz_in_row              = A_T_offsets[row + 1] - row_offset;
    f_t constraint_scale_factor = initial_scaling_view.cummulative_variable_scaling[row];
    for (int j = threadIdx.x; j < nnz_in_row; j += blockDim.x) {
      i_t col                   = A_T_indices[row_offset + j];
      f_t variable_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[col];
      A_T[row_offset + j] = A_T[row_offset + j] * constraint_scale_factor * variable_scale_factor;
    }
  }
}

// From pdlp/step_size_strategy/adaptive_step_size_strategy.cu

template <typename i_t, typename f_t>
__global__ void compute_actual_stepsizes(
  const typename adaptive_step_size_strategy_t<i_t, f_t>::view_t step_size_strategy_view,
  raft::device_span<f_t> primal_step_size,
  raft::device_span<f_t> dual_step_size,
  i_t batch_size)
{
  const int idx = threadIdx.x + blockIdx.x * blockDim.x;
  if (idx >= batch_size) { return; }

  const f_t step_size     = step_size_strategy_view.step_size[idx];
  const f_t primal_weight = step_size_strategy_view.primal_weight[idx];

  cuopt_assert(!isnan(step_size), "step size can't be nan");
  cuopt_assert(!isinf(step_size), "step size can't be inf");
  cuopt_assert(!isnan(primal_weight), "primal weight can't be nan");
  cuopt_assert(!isinf(primal_weight), "primal weight can't be inf");
  cuopt_assert(primal_weight != f_t(0.0), "primal weight must be non-zero");

  primal_step_size[idx] = step_size / primal_weight;
  dual_step_size[idx]   = step_size * primal_weight;
}

// From pdlp/termination_strategy/convergence_information.cu

template <typename i_t, typename f_t>
__global__ void compute_remaining_stats_kernel(
  typename convergence_information_t<i_t, f_t>::view_t convergence_information_view, int batch_size)
{
  const int idx = threadIdx.x + blockIdx.x * blockDim.x;
  if (idx >= batch_size) { return; }

  convergence_information_view.gap[idx] =
    raft::abs(convergence_information_view.primal_objective[idx] -
              convergence_information_view.dual_objective[idx]);
  convergence_information_view.abs_objective[idx] =
    raft::abs(convergence_information_view.primal_objective[idx]) +
    raft::abs(convergence_information_view.dual_objective[idx]);
}

template <typename i_t, typename f_t>
__global__ void apply_objective_scaling_and_offset(raft::device_span<f_t> objective,
                                                   f_t objective_scaling_factor,
                                                   raft::device_span<const f_t> objective_offsets,
                                                   int batch_size)
{
  const int idx = threadIdx.x + blockIdx.x * blockDim.x;
  if (idx >= batch_size) { return; }

  objective[idx] = objective_scaling_factor * (objective[idx] + objective_offsets[idx]);
}

// From pdlp/termination_strategy/termination_strategy.cu

template <typename i_t, typename f_t>
__global__ void check_termination_criteria_kernel(
  const typename convergence_information_t<i_t, f_t>::view_t convergence_information,
  const typename infeasibility_information_t<i_t, f_t>::view_t infeasibility_information,
  raft::device_span<i_t> termination_status,
  typename pdlp_solver_settings_t<i_t, f_t>::tolerances_t tolerance,
  bool infeasibility_detection,
  bool per_constraint_residual,
  i_t batch_size)
{
  const int idx = threadIdx.x + blockIdx.x * blockDim.x;
  if (idx >= batch_size) { return; }

  // test if gap optimal
  const bool optimal_gap =
    convergence_information.gap[idx] <=
    tolerance.absolute_gap_tolerance +
      tolerance.relative_gap_tolerance * convergence_information.abs_objective[idx];

  // test if respect constraints
  if (per_constraint_residual) {
    // In residual we store l_inf(residual_i - rel * b/c_i)
    const bool primal_feasible = convergence_information.relative_l_inf_primal_residual[idx] <=
                                 tolerance.absolute_primal_tolerance;
    // First check for optimality
    if (convergence_information.relative_l_inf_dual_residual[idx] <=
          tolerance.absolute_dual_tolerance &&
        primal_feasible && optimal_gap) {
      termination_status[idx] = (i_t)pdlp_termination_status_t::Optimal;
      return;
    } else if (primal_feasible)  // If not optimal maybe be at least primal feasible
    {
      termination_status[idx] = (i_t)pdlp_termination_status_t::PrimalFeasible;
      return;
    } else {
      termination_status[idx] = (i_t)pdlp_termination_status_t::NoTermination;
    }
  } else {
    const bool primal_feasible = convergence_information.l2_primal_residual[idx] <=
                                 tolerance.absolute_primal_tolerance +
                                   tolerance.relative_primal_tolerance *
                                     convergence_information.l2_norm_primal_right_hand_side[idx];
    if (convergence_information.l2_dual_residual[idx] <=
          tolerance.absolute_dual_tolerance +
            tolerance.relative_dual_tolerance *
              convergence_information.l2_norm_primal_linear_objective[idx] &&
        primal_feasible && optimal_gap) {
      termination_status[idx] = (i_t)pdlp_termination_status_t::Optimal;
      return;
    } else if (primal_feasible)  // If not optimal maybe be at least primal feasible
    {
      termination_status[idx] = (i_t)pdlp_termination_status_t::PrimalFeasible;
      return;
    } else {
      termination_status[idx] = (i_t)pdlp_termination_status_t::NoTermination;
    }
  }

  if (infeasibility_detection) {
    // test for primal infeasibility
    if (infeasibility_information.dual_ray_linear_objective[idx] > f_t(0.0) &&
        infeasibility_information.max_dual_ray_infeasibility[idx] /
            infeasibility_information.dual_ray_linear_objective[idx] <=
          tolerance.primal_infeasible_tolerance) {
      termination_status[idx] = (i_t)pdlp_termination_status_t::PrimalInfeasible;
      return;
    }

    // test for dual infeasibility
    //  for QP add && primal_ray_quadratic_norm / (-primal_ray_linear_objective)
    //  <=eps_dual_infeasible
    if (infeasibility_information.primal_ray_linear_objective[idx] < f_t(0.0) &&
        infeasibility_information.max_primal_ray_infeasibility[idx] /
            -(infeasibility_information.primal_ray_linear_objective[idx]) <=
          tolerance.dual_infeasible_tolerance) {
      termination_status[idx] = (i_t)pdlp_termination_status_t::DualInfeasible;
      return;
    }
  }
}

}  // namespace cuopt::mathematical_optimization::pdlp

#endif
