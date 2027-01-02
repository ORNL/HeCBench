/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The PDLP kernels in NVIDIA cuOpt, translated from ../pdlp-cuda/pdlp_kernels.h
//   https://github.com/NVIDIA/cuopt (commit b744068, version 26.12)
// The order and the names are the same.

#ifndef PDLP_KERNELS_H
#define PDLP_KERNELS_H

namespace cuopt::mathematical_optimization::pdlp {

// From pdlp/utils.cuh

// Sum over the work-group. The CUDA version reduces in each warp first.
template <typename f_t>
inline f_t deterministic_block_reduce(const sycl::nd_item<1>& item, f_t val)
{
  return sycl::reduce_over_group(item.get_group(), val, sycl::plus<f_t>());
}

// From pdlp/initial_scaling_strategy/initial_scaling.cu

// Row inf-norm of the scaled matrix, over the row-major matrix
template <typename i_t, typename f_t>
void inf_norm_row_kernel(
  const sycl::nd_item<1>& item,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view)
{
  for (int row = item.get_group(0); row < op_problem.n_constraints; row += item.get_group_range(0)) {
    i_t row_offset              = op_problem.offsets[row];
    i_t nnz_in_row              = op_problem.offsets[row + 1] - row_offset;
    f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];
    for (int j = item.get_local_id(0); j < nnz_in_row; j += item.get_local_range(0)) {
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
void inf_norm_col_kernel(
  const sycl::nd_item<1>& item,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  const f_t* A_T,
  const i_t* A_T_offsets,
  const i_t* A_T_indices)
{
  for (int col = item.get_group(0); col < op_problem.n_variables; col += item.get_group_range(0)) {
    i_t col_offset            = A_T_offsets[col];
    i_t nnz_in_col            = A_T_offsets[col + 1] - col_offset;
    f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
    for (int j = item.get_local_id(0); j < nnz_in_col; j += item.get_local_range(0)) {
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

template <typename i_t, typename f_t>
void pock_chambolle_scaling_kernel_row(
  const sycl::nd_item<1>& item,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  f_t alpha,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view)
{
  f_t accumulated_value = f_t(0);

  int row                     = item.get_group(0);
  i_t row_offset              = op_problem.offsets[row];
  i_t nnz_in_row              = op_problem.offsets[row + 1] - row_offset;
  f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];

  for (int j = item.get_local_id(0); j < nnz_in_row; j += item.get_local_range(0)) {
    i_t col                   = op_problem.variables[row_offset + j];
    f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
    f_t scaled_val =
      (op_problem.coefficients[row_offset + j] * constraint_scale_factor) * variable_scale_factor;
    f_t abs_val = raft::abs(scaled_val);

    // row part
    f_t row_val = raft::pow(abs_val, alpha);
    accumulated_value += row_val;
  }

  accumulated_value = deterministic_block_reduce<f_t>(item, accumulated_value);

  if (item.get_local_id(0) == 0)
    initial_scaling_view.iteration_constraint_matrix_scaling[row] = accumulated_value;
}

// All block browse through all the matrix but each block handle one column index
// This is to avoid multiple atomic between blocks and having indeterminism
template <typename i_t, typename f_t>
void pock_chambolle_scaling_kernel_col(
  const sycl::nd_item<1>& item,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  f_t alpha,
  typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  const f_t* A_T,
  const i_t* A_T_offsets,
  const i_t* A_T_indices)
{
  f_t accumulated_value = f_t(0);

  int col                   = item.get_group(0);
  i_t col_offset            = A_T_offsets[col];
  i_t nnz_in_col            = A_T_offsets[col + 1] - col_offset;
  f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];

  for (int j = item.get_local_id(0); j < nnz_in_col; j += item.get_local_range(0)) {
    i_t row                     = A_T_indices[col_offset + j];
    f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];
    f_t scaled_val = (A_T[col_offset + j] * constraint_scale_factor) * variable_scale_factor;
    f_t abs_val    = raft::abs(scaled_val);

    // col part
    // Add max with abs val in objective_matrix here for QP for cols
    f_t col_val = raft::pow(abs_val, f_t(2) - alpha);
    accumulated_value += col_val;
  }

  accumulated_value = deterministic_block_reduce<f_t>(item, accumulated_value);

  if (item.get_local_id(0) == 0) initial_scaling_view.iteration_variable_scaling[col] = accumulated_value;
}

// One row of Curtis-Reid's log-domain least-squares fit (see curtis_reid_scaling() below
// for the full description and references): row_log_scale[row] = mean over row's nonzeros
// of (-log|a_ij| - col_log_scale[col]). One block per row (like
// pock_chambolle_scaling_kernel_row), deterministic block-reduce, no atomics. Reads the
// coefficient as-if-already-scaled by whatever cumulative row/column scale exists so far
// (matching inf_norm_row_kernel/pock_chambolle_scaling_kernel_row's convention) -- although
// Curtis-Reid always runs first in the current fixed sequence (cummulative_* still all-1
// at that point), this keeps the fit correct if that ever changes.
template <typename i_t, typename f_t>
void curtis_reid_row_kernel(
  const sycl::nd_item<1>& item,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem,
  const f_t* cummulative_constraint_matrix_scaling,
  const f_t* cummulative_variable_scaling,
  const f_t* col_log_scale,
  f_t* row_log_scale)
{
  f_t accumulated_value = f_t(0);

  int row        = item.get_group(0);
  i_t row_offset = op_problem.offsets[row];
  i_t nnz_in_row = op_problem.offsets[row + 1] - row_offset;
  f_t row_scale  = cummulative_constraint_matrix_scaling[row];

  for (int j = item.get_local_id(0); j < nnz_in_row; j += item.get_local_range(0)) {
    i_t col     = op_problem.variables[row_offset + j];
    f_t abs_val = raft::max<f_t>(raft::abs(op_problem.coefficients[row_offset + j] * row_scale *
                                           cummulative_variable_scaling[col]),
                                 std::numeric_limits<f_t>::min());
    accumulated_value += -raft::log(abs_val) - col_log_scale[col];
  }

  accumulated_value = deterministic_block_reduce<f_t>(item, accumulated_value);

  if (item.get_local_id(0) == 0) {
    row_log_scale[row] = nnz_in_row > 0 ? accumulated_value / static_cast<f_t>(nnz_in_row) : f_t(0);
  }
}

// Column analogue of curtis_reid_row_kernel, over the transposed matrix (mirrors
// pock_chambolle_scaling_kernel_col).
template <typename i_t, typename f_t>
void curtis_reid_col_kernel(
  const sycl::nd_item<1>& item,
  i_t n_variables,
  const f_t* A_T,
  const i_t* A_T_offsets,
  const i_t* A_T_indices,
  const f_t* cummulative_constraint_matrix_scaling,
  const f_t* cummulative_variable_scaling,
  const f_t* row_log_scale,
  f_t* col_log_scale)
{
  f_t accumulated_value = f_t(0);

  int col        = item.get_group(0);
  i_t col_offset = A_T_offsets[col];
  i_t nnz_in_col = A_T_offsets[col + 1] - col_offset;
  f_t col_scale  = cummulative_variable_scaling[col];

  for (int j = item.get_local_id(0); j < nnz_in_col; j += item.get_local_range(0)) {
    i_t row     = A_T_indices[col_offset + j];
    f_t abs_val = raft::max<f_t>(
      raft::abs(A_T[col_offset + j] * col_scale * cummulative_constraint_matrix_scaling[row]),
      std::numeric_limits<f_t>::min());
    accumulated_value += -raft::log(abs_val) - row_log_scale[row];
  }

  accumulated_value = deterministic_block_reduce<f_t>(item, accumulated_value);

  if (item.get_local_id(0) == 0) {
    col_log_scale[col] = nnz_in_col > 0 ? accumulated_value / static_cast<f_t>(nnz_in_col) : f_t(0);
  }
}

template <typename i_t, typename f_t>
void scale_problem_kernel(
  const sycl::nd_item<1>& item,
  const typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  const typename mip::problem_t<i_t, f_t>::view_t op_problem)
{
  for (int row = item.get_group(0); row < op_problem.n_constraints; row += item.get_group_range(0)) {
    i_t row_offset              = op_problem.offsets[row];
    i_t nnz_in_row              = op_problem.offsets[row + 1] - row_offset;
    f_t constraint_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[row];

    for (int j = item.get_local_id(0); j < nnz_in_row; j += item.get_local_range(0)) {
      i_t col                   = op_problem.variables[row_offset + j];
      f_t variable_scale_factor = initial_scaling_view.cummulative_variable_scaling[col];
      op_problem.coefficients[row_offset + j] =
        op_problem.coefficients[row_offset + j] * constraint_scale_factor * variable_scale_factor;
    }
  }
}

template <typename i_t, typename f_t>
void scale_transposed_problem_kernel(
  const sycl::nd_item<1>& item,
  const typename pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t initial_scaling_view,
  f_t* A_T,
  i_t* A_T_offsets,
  i_t* A_T_indices)
{
  for (int row = item.get_group(0); row < initial_scaling_view.primal_size; row += item.get_group_range(0)) {
    i_t row_offset              = A_T_offsets[row];
    i_t nnz_in_row              = A_T_offsets[row + 1] - row_offset;
    f_t constraint_scale_factor = initial_scaling_view.cummulative_variable_scaling[row];
    for (int j = item.get_local_id(0); j < nnz_in_row; j += item.get_local_range(0)) {
      i_t col                   = A_T_indices[row_offset + j];
      f_t variable_scale_factor = initial_scaling_view.cummulative_constraint_matrix_scaling[col];
      A_T[row_offset + j] = A_T[row_offset + j] * constraint_scale_factor * variable_scale_factor;
    }
  }
}

// From pdlp/step_size_strategy/adaptive_step_size_strategy.cu

template <typename i_t, typename f_t>
void compute_actual_stepsizes(
  const sycl::nd_item<1>& item,
  const typename adaptive_step_size_strategy_t<i_t, f_t>::view_t step_size_strategy_view,
  raft::device_span<f_t> primal_step_size,
  raft::device_span<f_t> dual_step_size,
  i_t batch_size)
{
  const int idx = item.get_global_id(0);
  if (idx >= batch_size) { return; }

  const f_t step_size     = step_size_strategy_view.step_size[idx];
  const f_t primal_weight = step_size_strategy_view.primal_weight[idx];

  primal_step_size[idx] = step_size / primal_weight;
  dual_step_size[idx]   = step_size * primal_weight;
}

// From pdlp/termination_strategy/convergence_information.cu

template <typename i_t, typename f_t>
void compute_remaining_stats_kernel(
  const sycl::nd_item<1>& item,
  typename convergence_information_t<i_t, f_t>::view_t convergence_information_view, int batch_size)
{
  const int idx = item.get_global_id(0);
  if (idx >= batch_size) { return; }

  convergence_information_view.gap[idx] =
    raft::abs(convergence_information_view.primal_objective[idx] -
              convergence_information_view.dual_objective[idx]);
  convergence_information_view.abs_objective[idx] =
    raft::abs(convergence_information_view.primal_objective[idx]) +
    raft::abs(convergence_information_view.dual_objective[idx]);
}

template <typename i_t, typename f_t>
void apply_objective_scaling_and_offset(
  const sycl::nd_item<1>& item,
  raft::device_span<f_t> objective,
  f_t objective_scaling_factor,
  raft::device_span<const f_t> objective_offsets,
  int batch_size)
{
  const int idx = item.get_global_id(0);
  if (idx >= batch_size) { return; }

  objective[idx] = objective_scaling_factor * (objective[idx] + objective_offsets[idx]);
}

// From pdlp/termination_strategy/termination_strategy.cu

template <typename i_t, typename f_t>
void check_termination_criteria_kernel(
  const sycl::nd_item<1>& item,
  const typename convergence_information_t<i_t, f_t>::view_t convergence_information,
  const typename infeasibility_information_t<i_t, f_t>::view_t infeasibility_information,
  raft::device_span<i_t> termination_status,
  typename pdlp_solver_settings_t<i_t, f_t>::tolerances_t tolerance,
  bool infeasibility_detection,
  bool per_constraint_residual,
  i_t batch_size)
{
  const int idx = item.get_global_id(0);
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
