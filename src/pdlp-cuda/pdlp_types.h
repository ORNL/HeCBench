// The cuOpt and RAFT types that the code in pdlp_functors.h and pdlp_kernels.h refers to,
// with only the members used. The CUDA, HIP and SYCL versions share this file.
// support.h includes it after defining HD, HDI and double2.

#ifndef PDLP_TYPES_H
#define PDLP_TYPES_H

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace raft {

template <typename T>
struct device_span {
  T* ptr = nullptr;
  size_t count = 0;
  HD device_span() {}
  HD device_span(T* p, size_t n) : ptr(p), count(n) {}
  // From T to const T. A template is not a copy constructor, so the type stays trivially copyable.
  template <typename U, typename = std::enable_if_t<std::is_same_v<const U, T>>>
  HD device_span(const device_span<U>& s) : ptr(s.ptr), count(s.count) {}
  HD T& operator[](size_t i) const { return ptr[i]; }
};

}  // namespace raft

namespace cuopt {

// From utilities/type_2.hpp
template <typename T> struct type_2 { using type = void; };
template <> struct type_2<double> { using type = double2; };

template <typename f_t2> HDI auto& get_lower(f_t2& value) { return value.x; }
template <typename f_t2> HDI auto& get_upper(f_t2& value) { return value.y; }

namespace mathematical_optimization {

namespace mip {

template <typename i_t, typename f_t>
struct problem_t {
  struct view_t {
    i_t n_constraints;
    i_t n_variables;
    raft::device_span<f_t> coefficients;
    raft::device_span<i_t> variables;
    raft::device_span<i_t> offsets;
  };
};

}  // namespace mip

namespace pdlp {

template <typename i_t, typename f_t>
struct pdlp_initial_scaling_strategy_t {
  struct view_t {
    i_t primal_size;
    i_t dual_size;
    raft::device_span<f_t> iteration_constraint_matrix_scaling;
    raft::device_span<f_t> iteration_variable_scaling;
    raft::device_span<f_t> cummulative_constraint_matrix_scaling;
    raft::device_span<f_t> cummulative_variable_scaling;
  };
};

template <typename i_t, typename f_t>
struct adaptive_step_size_strategy_t {
  struct view_t {
    raft::device_span<f_t> primal_weight;
    raft::device_span<f_t> step_size;
  };
};

template <typename i_t, typename f_t>
struct convergence_information_t {
  struct view_t {
    raft::device_span<const f_t> l2_norm_primal_linear_objective;
    raft::device_span<const f_t> l2_norm_primal_right_hand_side;
    raft::device_span<f_t> primal_objective;
    raft::device_span<f_t> dual_objective;
    raft::device_span<f_t> l2_primal_residual;
    raft::device_span<f_t> l2_dual_residual;
    raft::device_span<f_t> relative_l_inf_primal_residual;  // not used
    raft::device_span<f_t> relative_l_inf_dual_residual;    // not used
    raft::device_span<f_t> gap;
    raft::device_span<f_t> abs_objective;
  };
};

// Infeasibility detection is off by default, so these are never read
template <typename i_t, typename f_t>
struct infeasibility_information_t {
  struct view_t {
    raft::device_span<f_t> max_primal_ray_infeasibility;
    raft::device_span<f_t> primal_ray_linear_objective;
    raft::device_span<f_t> max_dual_ray_infeasibility;
    raft::device_span<f_t> dual_ray_linear_objective;
  };
};

template <typename i_t, typename f_t>
struct pdlp_solver_settings_t {
  struct tolerances_t {
    f_t absolute_dual_tolerance     = 1.0e-4;
    f_t relative_dual_tolerance     = 1.0e-4;
    f_t absolute_primal_tolerance   = 1.0e-4;
    f_t relative_primal_tolerance   = 1.0e-4;
    f_t absolute_gap_tolerance      = 1.0e-4;
    f_t relative_gap_tolerance      = 1.0e-4;
    f_t primal_infeasible_tolerance = 1.0e-10;
    f_t dual_infeasible_tolerance   = 1.0e-10;
  };
};

enum class pdlp_termination_status_t : int8_t {
  NoTermination = 0,
  Optimal,
  PrimalInfeasible,
  DualInfeasible,
  PrimalFeasible
};

// The defaults (Stable3) in
// cpp/include/cuopt/mathematical_optimization/pdlp/pdlp_hyper_params.cuh
struct pdlp_hyper_params_t {
  int default_l_inf_ruiz_iterations             = 10;
  int number_of_curtis_reid_iterations          = 10;
  double default_alpha_pock_chambolle_rescaling = 1.0;
  double default_artificial_restart_threshold   = 0.36;
  double initial_primal_weight_c_scaling        = 1.0;
  int major_iteration                           = 200;
  double sufficient_reduction_for_restart       = 0.2;
  double necessary_reduction_for_restart        = 0.8;
  double reflection_coefficient                 = 1.0;
  double restart_k_p                            = 0.99;
  double restart_k_i                            = 0.01;
  double restart_k_d                            = 0.0;
  double restart_i_smooth                       = 0.3;
};

// Sizes of a reduction over a vector, the same in every version. cuOpt calls
// cub::DeviceReduce, but each library chooses the number of groups in its own way.
constexpr int reduce_group_size  = 128;
constexpr int reduce_group_items = 16 * reduce_group_size;  // elements in a group
inline int reduce_num_groups(int n) { return (n + reduce_group_items - 1) / reduce_group_items; }

}  // namespace pdlp
}  // namespace mathematical_optimization
}  // namespace cuopt

#endif
