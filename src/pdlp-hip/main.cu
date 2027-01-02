// Primal-dual hybrid gradient for linear programming (PDLP) on the Mean-CVaR
// portfolio optimization problem.
//
// The kernels are those of NVIDIA cuOpt (pdlp_kernels.h, pdlp_functors.h). This file calls them
// in the order of the default single-GPU solver of cuOpt (Stable3): restarted
// Halpern iterations with reflection. Presolve, batch and multi-GPU modes,
// mixed precision, and CUDA graphs are left out.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "support.h"
#include "../pdlp-cuda/pdlp_functors.h"
#include "../pdlp-cuda/pdlp_kernels.h"
#include "../pdlp-cuda/cvar.h"
#include "../pdlp-cuda/reference.h"

using namespace cuopt;
using namespace cuopt::mathematical_optimization;
using namespace cuopt::mathematical_optimization::pdlp;

using i_t  = int;
using f_t  = double;
using f_t2 = type_2<f_t>::type;
template <typename T>
using dvec = rmm::device_uvector<T>;

static const hipStream_t stream = 0;
constexpr i_t block_size = 128;  // pdlp/pdlp_constants.hpp

template <typename T>
static raft::device_span<T> make_span(dvec<T>& v) { return {v.data(), v.size()}; }

static double seconds(std::chrono::steady_clock::time_point since)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

// A vector and its hipSPARSE descriptor
struct spvec : dvec<f_t> {
  hipsparseDnVecDescr_t descr;
  explicit spvec(size_t n) : dvec<f_t>(n)
  {
    CHECK(hipsparseCreateDnVec(&descr, n, data(), HIP_R_64F));
  }
  ~spvec() { hipsparseDestroyDnVec(descr); }
};

// rocPRIM calls a constant functor, but some functors of cuOpt are not constant
template <typename Op>
struct const_op {
  mutable Op op;
  template <typename... T>
  __device__ __forceinline__ auto operator()(const T&... args) const { return op(args...); }
};

// Element-wise operation on any number of inputs
template <typename In, typename Out, typename Op>
static void elementwise(In in, Out out, size_t n, Op op)
{
  CHECK(hipcub::DeviceTransform::Transform(in, out, n, const_op<Op>{op}, stream));
}

// Each block adds op(in[i]) over its own range of reduce_group_items elements
template <typename In, typename Op>
__global__ void transform_reduce_kernel(In in, f_t* out, i_t n, Op op)
{
  __shared__ f_t shared[reduce_group_size / raft::WarpSize];
  const i_t begin = blockIdx.x * reduce_group_items;
  const i_t end   = raft::min(begin + reduce_group_items, n);
  f_t sum = 0;
  for (i_t i = begin + threadIdx.x; i < end; i += blockDim.x) sum += op(in[i]);
  sum = deterministic_block_reduce<f_t, reduce_group_size>(
    raft::device_span<f_t>{shared, reduce_group_size / raft::WarpSize}, sum);
  if (threadIdx.x == 0) out[blockIdx.x] = sum;
}

// One block adds the results of the blocks
__global__ void reduce_partials_kernel(const f_t* partials, f_t* out, i_t n)
{
  __shared__ f_t shared[reduce_group_size / raft::WarpSize];
  f_t sum = 0;
  for (i_t i = threadIdx.x; i < n; i += blockDim.x) sum += partials[i];
  sum = deterministic_block_reduce<f_t, reduce_group_size>(
    raft::device_span<f_t>{shared, reduce_group_size / raft::WarpSize}, sum);
  if (threadIdx.x == 0) *out = sum;
}

// out = the sum of op(in[i])
template <typename In, typename Op>
static void transform_reduce(In in, f_t* out, i_t n, dvec<f_t>& partials, Op op)
{
  const i_t groups = reduce_num_groups(n);
  transform_reduce_kernel<<<groups, reduce_group_size, 0, stream>>>(in, partials.data(), n, op);
  reduce_partials_kernel<<<1, reduce_group_size, 0, stream>>>(partials.data(), out, groups);
  CHECK(hipPeekAtLastError());
}

static void copy(dvec<f_t>& dst, const dvec<f_t>& src)
{
  CHECK(hipMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(f_t), hipMemcpyDeviceToDevice,
                       stream));
}

// Libraries, and the constants one and zero on the device
struct handle_t {
  hipblasHandle_t blas;
  hipsparseHandle_t sparse;
  dvec<f_t> one{std::vector<f_t>{1}}, zero{std::vector<f_t>{0}};
  handle_t()
  {
    CHECK(hipblasCreate(&blas));
    CHECK(hipblasSetPointerMode(blas, HIPBLAS_POINTER_MODE_DEVICE));
    CHECK(hipsparseCreate(&sparse));
    CHECK(hipsparseSetPointerMode(sparse, HIPSPARSE_POINTER_MODE_DEVICE));
  }
  ~handle_t()
  {
    hipblasDestroy(blas);
    hipsparseDestroy(sparse);
  }
  void dot(size_t n, const dvec<f_t>& x, const dvec<f_t>& y, dvec<f_t>& result)
  {
    CHECK(hipblasDdot(blas, (int)n, x.data(), 1, y.data(), 1, result.data()));
  }
  void norm(const dvec<f_t>& x, dvec<f_t>& result)
  {
    CHECK(hipblasDnrm2(blas, (int)x.size(), x.data(), 1, result.data()));
  }
};

struct matrix_t {
  handle_t& h;
  dvec<i_t> offsets, indices;
  dvec<f_t> values;
  hipsparseSpMatDescr_t descr;
  void* buffer = nullptr;

  matrix_t(handle_t& h, const csr_t& A)
    : h(h), offsets(A.offsets), indices(A.indices), values(A.values)
  {
    CHECK(hipsparseCreateCsr(&descr, A.rows, A.cols, A.values.size(), offsets.data(),
                             indices.data(), values.data(), HIPSPARSE_INDEX_32I,
                             HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F));
    spvec x(A.cols), y(A.rows);
    size_t bytes = 0;
    CHECK(hipsparseSpMV_bufferSize(h.sparse, HIPSPARSE_OPERATION_NON_TRANSPOSE, h.one.data(), descr,
                                   x.descr, h.zero.data(), y.descr, HIP_R_64F,
                                   HIPSPARSE_SPMV_CSR_ALG2, &bytes));
    CHECK(hipMalloc(&buffer, bytes));
    // Analyze the sparsity pattern, which does not change when the values are scaled
    CHECK(hipsparseSpMV_preprocess(h.sparse, HIPSPARSE_OPERATION_NON_TRANSPOSE, h.one.data(), descr,
                                   x.descr, h.zero.data(), y.descr, HIP_R_64F,
                                   HIPSPARSE_SPMV_CSR_ALG2, buffer));
  }
  ~matrix_t()
  {
    hipsparseDestroySpMat(descr);
    CHECK(hipFree(buffer));
  }
  // y = A x
  void spmv(const spvec& x, spvec& y)
  {
    CHECK(hipsparseSpMV(h.sparse, HIPSPARSE_OPERATION_NON_TRANSPOSE, h.one.data(), descr, x.descr,
                        h.zero.data(), y.descr, HIP_R_64F, HIPSPARSE_SPMV_CSR_ALG2, buffer));
  }
};

static std::vector<f_t2> make_bounds(const lp_t& lp)
{
  std::vector<f_t2> b(lp.var_lb.size());
  for (size_t i = 0; i < b.size(); i++) b[i] = {lp.var_lb[i], lp.var_ub[i]};
  return b;
}

// A linear program on the device
struct problem_t {
  i_t m, n;
  matrix_t A, At;
  dvec<f_t> c, con_lb, con_ub;
  dvec<f_t2> bounds;
  problem_t(handle_t& h, const lp_t& lp)
    : m(lp.A.rows), n(lp.A.cols), A(h, lp.A), At(h, lp.At), c(lp.c), con_lb(lp.con_lb),
      con_ub(lp.con_ub), bounds(make_bounds(lp))
  {
  }
  mip::problem_t<i_t, f_t>::view_t view()
  {
    return {m, n, make_span(A.values), make_span(A.indices), make_span(A.offsets)};
  }
};

struct result_t {
  bool optimal = false;
  int iterations = 0, restarts = 0;
  double setup_time = 0, loop_time = 0;
  f_t primal_objective = 0, dual_objective = 0;
};

struct pdlp_solver_t {
  // scaled is overwritten; problem holds the original problem
  pdlp_solver_t(handle_t& h, problem_t& problem, problem_t& scaled, f_t tol)
    : h(h), problem(problem), scaled(scaled), m(problem.m), n(problem.n), x(n), y(m),
      next_x(n), next_y(m), reflected_x(n), reflected_y(m), slack(n), last_x(n), last_y(m),
      Aty(n), next_Aty(n), Ax(m), delta_x(n), delta_y(m), tmp_x(n), tmp_y(m),
      row_iter(m), row_scale(std::vector<f_t>(m, 1)), col_iter(n),
      col_scale(std::vector<f_t>(n, 1)), primal_residual(m), primal_slack(m), dual_residual(n)
  {
    tolerance.absolute_dual_tolerance = tolerance.relative_dual_tolerance = tol;
    tolerance.absolute_primal_tolerance = tolerance.relative_primal_tolerance = tol;
    tolerance.absolute_gap_tolerance = tolerance.relative_gap_tolerance = tol;
  }

  result_t solve(int max_iterations);
  std::vector<f_t> primal() const { return next_x.host(); }
  std::vector<f_t> dual() const { return next_y.host(); }

  handle_t& h;
  problem_t &problem, &scaled;
  const i_t m, n;  // constraints, variables
  const pdlp_hyper_params_t hyper_params;
  pdlp_solver_settings_t<i_t, f_t>::tolerances_t tolerance;

  // x, y: current solution; next: projected; last: solution at the last restart
  spvec x, y, next_x, next_y, reflected_x, reflected_y, slack, last_x, last_y;
  spvec Aty, next_Aty, Ax, delta_x, delta_y, tmp_x, tmp_y;
  dvec<f_t> row_iter, row_scale, col_iter, col_scale;
  dvec<f_t> primal_residual, primal_slack, dual_residual;

  dvec<f_t> bound_rescaling{1}, objective_rescaling{1}, halpern_weight{1};
  dvec<f_t> step_size{1}, primal_step_size{1}, dual_step_size{1};
  dvec<f_t> primal_weight{std::vector<f_t>{1}}, best_primal_weight{std::vector<f_t>{1}};
  dvec<f_t> interaction{1}, norm_delta_x{1}, norm_delta_y{1}, distance_x{1}, distance_y{1};
  dvec<f_t> norm_b{1}, norm_c{1}, primal_objective{1}, dual_objective{1}, objective_offset{1};
  dvec<f_t> l2_primal{1}, l2_dual{1}, gap{1}, abs_objective{1}, dual_dot{1}, sum_slack{1};
  dvec<i_t> status{1}, restart_age{1};
  dvec<f_t> partials{(size_t)reduce_num_groups(std::max(m, n))};  // of reductions

  f_t fixed_point_error         = std::numeric_limits<f_t>::infinity();
  f_t initial_fixed_point_error = std::numeric_limits<f_t>::infinity();
  f_t last_trial_error          = std::numeric_limits<f_t>::infinity();
  f_t weight_error_sum = 0, weight_last_error = 0;
  f_t best_residual_gap = std::numeric_limits<f_t>::infinity();
  i_t age = 0;  // iterations since the last restart

  pdlp_initial_scaling_strategy_t<i_t, f_t>::view_t scaling_view()
  {
    return {n, m, make_span(row_iter), make_span(col_iter), make_span(row_scale),
            make_span(col_scale)};
  }
  convergence_information_t<i_t, f_t>::view_t convergence_view()
  {
    return {make_span(norm_c), make_span(norm_b), make_span(primal_objective),
            make_span(dual_objective), make_span(l2_primal), make_span(l2_dual),
            {}, {}, make_span(gap), make_span(abs_objective)};
  }

  template <typename Op>
  void fold_scaling(Op op)
  {
    elementwise(rocprim::make_tuple(row_scale.data(), row_iter.data()), row_scale.data(), m, op);
    elementwise(rocprim::make_tuple(col_scale.data(), col_iter.data()), col_scale.data(), n, op);
  }

  void compute_scaling();
  void scale_problem();
  void unscale_solution();
  void scale_solution();
  void compute_initial_step_size();
  void take_step(bool should_major);
  void compute_fixed_error(bool restarted);
  bool converged();
  bool should_restart(i_t total);
  void restart();
};

// Curtis-Reid, Ruiz, and Pock-Chambolle scaling
void pdlp_solver_t::compute_scaling()
{
  constexpr i_t threads = 128;
  for (int i = 0; i < hyper_params.number_of_curtis_reid_iterations; i++) {
    curtis_reid_row_kernel<i_t, f_t, threads><<<m, threads, 0, stream>>>(
      scaled.view(), row_scale.data(), col_scale.data(), col_iter.data(), row_iter.data());
    curtis_reid_col_kernel<i_t, f_t, threads><<<n, threads, 0, stream>>>(
      n, scaled.At.values.data(), scaled.At.offsets.data(), scaled.At.indices.data(),
      row_scale.data(), col_scale.data(), row_iter.data(), col_iter.data());
  }
  fold_scaling(a_times_exp_clamped_b<f_t>(f_t(30)));

  const i_t row_blocks = (m + block_size - 1) / block_size;
  const i_t col_blocks = (n + block_size - 1) / block_size;
  for (int i = 0; i < hyper_params.default_l_inf_ruiz_iterations; i++) {
    CHECK(hipMemsetAsync(row_iter.data(), 0, sizeof(f_t) * m, stream));
    CHECK(hipMemsetAsync(col_iter.data(), 0, sizeof(f_t) * n, stream));
    inf_norm_row_kernel<i_t, f_t><<<row_blocks, std::min(n, block_size), 0, stream>>>(
      scaled.view(), scaling_view());
    inf_norm_col_kernel<i_t, f_t><<<col_blocks, std::min(m, block_size), 0, stream>>>(
      scaled.view(), scaling_view(), scaled.At.values.data(), scaled.At.offsets.data(),
      scaled.At.indices.data());
    fold_scaling(a_divides_sqrt_b_bounded<f_t>());
  }

  const f_t alpha = hyper_params.default_alpha_pock_chambolle_rescaling;
  pock_chambolle_scaling_kernel_row<i_t, f_t, threads><<<m, threads, 0, stream>>>(
    scaled.view(), alpha, scaling_view());
  pock_chambolle_scaling_kernel_col<i_t, f_t, threads><<<n, threads, 0, stream>>>(
    scaled.view(), alpha, scaling_view(), scaled.At.values.data(), scaled.At.offsets.data(),
    scaled.At.indices.data());
  fold_scaling(a_divides_sqrt_b_bounded<f_t>());
  CHECK(hipPeekAtLastError());
}

void pdlp_solver_t::scale_problem()
{
  const i_t row_blocks = (m + block_size - 1) / block_size;
  const i_t col_blocks = (n + block_size - 1) / block_size;
  scale_problem_kernel<i_t, f_t><<<row_blocks, std::min(n, block_size), 0, stream>>>(
    scaling_view(), scaled.view());
  scale_transposed_problem_kernel<i_t, f_t><<<col_blocks, std::min(m, block_size), 0, stream>>>(
    scaling_view(), scaled.At.values.data(), scaled.At.offsets.data(), scaled.At.indices.data());
  CHECK(hipPeekAtLastError());

  elementwise(rocprim::make_tuple(scaled.c.data(), problem_wrap_container(col_scale)),
              scaled.c.data(), n, thrust::multiplies<f_t>{});
  elementwise(rocprim::make_tuple(scaled.bounds.data(), problem_wrap_container(col_scale)),
              scaled.bounds.data(), n, divide_check_zero<f_t, f_t2>());
  elementwise(rocprim::make_tuple(scaled.con_lb.data(), problem_wrap_container(row_scale)),
              scaled.con_lb.data(), m, thrust::multiplies<f_t>{});
  elementwise(rocprim::make_tuple(scaled.con_ub.data(), problem_wrap_container(row_scale)),
              scaled.con_ub.data(), m, thrust::multiplies<f_t>{});

  // Rescale the bounds and the objective by their norms
  transform_reduce(thrust::make_zip_iterator(scaled.con_lb.data(), scaled.con_ub.data()),
                   bound_rescaling.data(), m, partials, rhs_sum_of_squares_t<f_t>{});
  elementwise(bound_rescaling.data(), bound_rescaling.data(), 1,
              rescaling_from_squared_norm_op<f_t>{});
  transform_reduce(scaled.c.data(), objective_rescaling.data(), n, partials,
                   weighted_square_op<f_t>{f_t(hyper_params.initial_primal_weight_c_scaling)});
  elementwise(objective_rescaling.data(), objective_rescaling.data(), 1,
              rescaling_from_squared_norm_op<f_t>{});

  elementwise(rocprim::make_tuple(scaled.con_lb.data(), scaled.con_ub.data(),
                                  batch_wrapped_container(bound_rescaling, m)),
              thrust::make_zip_iterator(scaled.con_lb.data(), scaled.con_ub.data()), m,
              [] __device__(f_t constraint_lower_bound, f_t constraint_upper_bound,
                            f_t bound_rescaling) -> thrust::tuple<f_t, f_t> {
                return {constraint_lower_bound * bound_rescaling,
                        constraint_upper_bound * bound_rescaling};
              });
  elementwise(scaled.bounds.data(), scaled.bounds.data(), n,
              [bound_rescaling = bound_rescaling.data()] __device__(f_t2 variable_bounds) -> f_t2 {
                return {variable_bounds.x * *bound_rescaling, variable_bounds.y * *bound_rescaling};
              });
  elementwise(rocprim::make_tuple(scaled.c.data(), batch_wrapped_container(objective_rescaling, n)),
              scaled.c.data(), n, thrust::multiplies<f_t>{});
}

// Solutions of the scaled problem -> solutions of the original problem
void pdlp_solver_t::unscale_solution()
{
  const auto mul = thrust::multiplies<f_t>{};
  const auto div = batch_safe_div<f_t>();
  auto apply = [&](dvec<f_t>& v, const dvec<f_t>& scale, const dvec<f_t>& rescaling, auto op) {
    const i_t size = (i_t)v.size();
    elementwise(rocprim::make_tuple(v.data(), batch_wrapped_container(rescaling, size)), v.data(),
                size, div);
    elementwise(rocprim::make_tuple(v.data(), problem_wrap_container(scale)), v.data(), size, op);
  };
  apply(next_x, col_scale, bound_rescaling, mul);
  apply(next_y, row_scale, objective_rescaling, mul);
  apply(slack, col_scale, objective_rescaling, div);
}

void pdlp_solver_t::scale_solution()
{
  const auto mul = thrust::multiplies<f_t>{};
  const auto div = batch_safe_div<f_t>();
  auto apply = [&](dvec<f_t>& v, const dvec<f_t>& scale, const dvec<f_t>& rescaling, auto op) {
    const i_t size = (i_t)v.size();
    elementwise(rocprim::make_tuple(v.data(), problem_wrap_container(scale)), v.data(), size, op);
    elementwise(rocprim::make_tuple(v.data(), batch_wrapped_container(rescaling, size)), v.data(),
                size, mul);
  };
  apply(next_x, col_scale, bound_rescaling, div);
  apply(next_y, row_scale, objective_rescaling, div);
  apply(slack, col_scale, objective_rescaling, mul);
}

// 0.998 / (largest singular value of A), by power iteration
void pdlp_solver_t::compute_initial_step_size()
{
  constexpr f_t scaling_factor = f_t{0.998};
  constexpr int max_iterations = 5000;
  constexpr f_t tolerance      = f_t{1e-4};

  const std::vector<f_t> probe = make_singular_value_probe<f_t>(m);
  spvec z(m), q(m);
  CHECK(hipMemcpy(z.data(), probe.data(), m * sizeof(f_t), hipMemcpyHostToDevice));
  dvec<f_t> norm_q(1), sigma_max_sq(1), residual_norm(1);

  for (int i = 0; i < max_iterations; ++i) {
    copy(q, z);
    h.norm(q, norm_q);
    elementwise(q.data(), q.data(), m, divide_by_device_scalar_t<f_t>{norm_q.data()});
    scaled.At.spmv(q, tmp_x);
    scaled.A.spmv(tmp_x, z);
    h.dot(m, q, z, sigma_max_sq);
    elementwise(rocprim::make_tuple(q.data(), z.data()), q.data(), m,
                residual_fma_neg_scalar_t<f_t>{sigma_max_sq.data()});
    h.norm(q, residual_norm);
    if (residual_norm.element(0) < tolerance) break;
  }
  step_size.set_element(0, scaling_factor / std::sqrt(sigma_max_sq.element(0)));

  compute_actual_stepsizes<i_t, f_t><<<1, 1, 0, stream>>>(
    adaptive_step_size_strategy_t<i_t, f_t>::view_t{make_span(primal_weight),
                                                    make_span(step_size)},
    make_span(primal_step_size), make_span(dual_step_size), 1);
  CHECK(hipPeekAtLastError());
}

// One iteration. A major step also stores the projected solution and the slack.
void pdlp_solver_t::take_step(bool should_major)
{
  const f_t reflection = hyper_params.reflection_coefficient;
  elementwise(restart_age.data(), halpern_weight.data(), 1,
              halpern_weight_from_iteration<i_t, f_t>{});

  scaled.At.spmv(y, Aty);
  const auto primal_in =
    rocprim::make_tuple(x.data(), last_x.data(), scaled.c.data(), Aty.data(), scaled.bounds.data());
  if (should_major)
    elementwise(
      primal_in,
      thrust::make_zip_iterator(next_x.data(), slack.data(), reflected_x.data(), x.data()), n,
      primal_reflected_major_projection<f_t>(primal_step_size.data(), halpern_weight.data(),
                                             reflection));
  else
    elementwise(
      primal_in, thrust::make_zip_iterator(reflected_x.data(), x.data()), n,
      primal_reflected_projection<f_t>(primal_step_size.data(), halpern_weight.data(), reflection));

  scaled.A.spmv(reflected_x, Ax);
  const auto dual_in = rocprim::make_tuple(y.data(), last_y.data(), Ax.data(), scaled.con_lb.data(),
                                           scaled.con_ub.data());
  if (should_major)
    elementwise(dual_in, thrust::make_zip_iterator(next_y.data(), reflected_y.data(), y.data()), m,
                dual_reflected_major_projection<f_t>(dual_step_size.data(), halpern_weight.data(),
                                                     reflection));
  else
    elementwise(
      dual_in, thrust::make_zip_iterator(reflected_y.data(), y.data()), m,
      dual_reflected_projection<f_t>(dual_step_size.data(), halpern_weight.data(), reflection));
}

void pdlp_solver_t::compute_fixed_error(bool restarted)
{
  elementwise(rocprim::make_tuple(reflected_x.data(), next_x.data()), delta_x.data(), n,
              thrust::minus<f_t>{});
  elementwise(rocprim::make_tuple(reflected_y.data(), next_y.data()), delta_y.data(), m,
              thrust::minus<f_t>{});

  scaled.At.spmv(reflected_y, next_Aty);
  elementwise(rocprim::make_tuple(next_Aty.data(), Aty.data()), tmp_x.data(), n, thrust::minus<>{});
  h.dot(n, tmp_x, delta_x, interaction);
  h.dot(n, delta_x, delta_x, norm_delta_x);
  h.dot(m, delta_y, delta_y, norm_delta_y);

  fixed_error_computation<f_t>(norm_delta_x.element(0), norm_delta_y.element(0),
                               primal_weight.element(0), step_size.element(0),
                               interaction.element(0), &fixed_point_error);
  if (restarted) initial_fixed_point_error = fixed_point_error;
}

// Evaluate the termination criteria on the original problem
bool pdlp_solver_t::converged()
{
  // Primal residual and objective
  problem.A.spmv(next_x, tmp_y);
  elementwise(rocprim::make_tuple(tmp_y.data(), problem_wrap_container(problem.con_lb),
                                  problem_wrap_container(problem.con_ub), next_y.data()),
              thrust::make_zip_iterator(primal_residual.data(), primal_slack.data()), m,
              [] HD(f_t Ax, f_t lower, f_t upper, f_t dual) -> thrust::tuple<f_t, f_t> {
                const f_t clamped_Ax = raft::max(lower, raft::min(Ax, upper));
                return {Ax - clamped_Ax, raft::max(dual, f_t(0.0)) * finite_or_zero(lower) +
                                           raft::min(dual, f_t(0.0)) * finite_or_zero(upper)};
              });
  h.dot(n, next_x, problem.c, primal_objective);
  apply_objective_scaling_and_offset<i_t, f_t><<<1, 1, 0, stream>>>(
    make_span(primal_objective), f_t(1), make_span(objective_offset), 1);
  h.norm(primal_residual, l2_primal);

  // Dual residual and objective
  problem.At.spmv(next_y, tmp_x);
  elementwise(rocprim::make_tuple(problem_wrap_container(problem.c), tmp_x.data()), tmp_x.data(), n,
              thrust::minus<>{});
  elementwise(rocprim::make_tuple(tmp_x.data(), slack.data()), dual_residual.data(), n,
              thrust::minus<>{});
  h.dot(n, slack, next_x, dual_dot);
  transform_reduce(primal_slack.data(), sum_slack.data(), m, partials,
                   [] __device__(f_t v) { return v; });
  elementwise(rocprim::make_tuple(dual_dot.data(), sum_slack.data()), dual_objective.data(), 1,
              thrust::plus<>{});
  apply_objective_scaling_and_offset<i_t, f_t><<<1, 1, 0, stream>>>(
    make_span(dual_objective), f_t(1), make_span(objective_offset), 1);
  h.norm(dual_residual, l2_dual);

  compute_remaining_stats_kernel<i_t, f_t><<<1, 1, 0, stream>>>(convergence_view(), 1);
  check_termination_criteria_kernel<i_t, f_t><<<1, 1, 0, stream>>>(
    convergence_view(), infeasibility_information_t<i_t, f_t>::view_t{}, make_span(status),
    tolerance, false, false, 1);
  CHECK(hipPeekAtLastError());
  return status.element(0) == (i_t)pdlp_termination_status_t::Optimal;
}

// should_cupdlpx_restart in pdlp/restart_strategy/pdlp_restart_strategy.cu
bool pdlp_solver_t::should_restart(i_t total)
{
  bool result = false;
  if (total == hyper_params.major_iteration) {
    result = true;
  } else if (total > hyper_params.major_iteration) {
    result =
      fixed_point_error <=
        hyper_params.sufficient_reduction_for_restart * initial_fixed_point_error ||
      (fixed_point_error <=
         hyper_params.necessary_reduction_for_restart * initial_fixed_point_error &&
       fixed_point_error > last_trial_error) ||
      age >= hyper_params.default_artificial_restart_threshold * total;
  }
  last_trial_error = fixed_point_error;
  return result;
}

// cupdlpx_restart in pdlp/restart_strategy/pdlp_restart_strategy.cu
void pdlp_solver_t::restart()
{
  elementwise(rocprim::make_tuple(last_x.data(), next_x.data()), tmp_x.data(), n,
              a_sub_scalar_times_b<f_t>(h.one.data()));
  h.dot(n, tmp_x, tmp_x, distance_x);
  elementwise(rocprim::make_tuple(last_y.data(), next_y.data()), tmp_y.data(), m,
              a_sub_scalar_times_b<f_t>(h.one.data()));
  h.dot(m, tmp_y, tmp_y, distance_y);

  f_t weight = primal_weight.element(0), best_weight = best_primal_weight.element(0);
  f_t primal_step = primal_step_size.element(0), dual_step = dual_step_size.element(0);
  cupdlpx_new_primal_weight_computation<f_t>(
    distance_x.element(0), distance_y.element(0),
    l2_dual.element(0) / (f_t(1.0) + norm_c.element(0)),
    l2_primal.element(0) / (f_t(1.0) + norm_b.element(0)), step_size.element(0),
    &weight_error_sum, &weight_last_error, &weight, &best_weight, &primal_step, &dual_step,
    &best_residual_gap, hyper_params.restart_k_p, hyper_params.restart_k_i,
    hyper_params.restart_k_d, hyper_params.restart_i_smooth);
  primal_weight.set_element(0, weight);
  best_primal_weight.set_element(0, best_weight);
  primal_step_size.set_element(0, primal_step);
  dual_step_size.set_element(0, dual_step);

  copy(last_x, next_x);
  copy(x, next_x);
  copy(last_y, next_y);
  copy(y, next_y);
  age = 0;
  restart_age.set_element(0, 0);
  last_trial_error = std::numeric_limits<f_t>::infinity();
}

result_t pdlp_solver_t::solve(const int max_iterations)
{
  result_t result;
  CHECK(hipDeviceSynchronize());
  auto start = std::chrono::steady_clock::now();

  // Norms for the relative tolerances
  h.norm(problem.c, norm_c);
  transform_reduce(thrust::make_zip_iterator(problem.con_lb.data(), problem.con_ub.data()),
                   norm_b.data(), m, partials, rhs_sum_of_squares_t<f_t>{});
  elementwise(norm_b.data(), norm_b.data(), 1, sqrt_func_t<f_t>{});

  compute_scaling();
  scale_problem();
  compute_initial_step_size();
  elementwise(rocprim::make_tuple(x.data(), problem_wrap_container(scaled.bounds)), x.data(), n,
              clamp<f_t, f_t2>());

  CHECK(hipDeviceSynchronize());
  result.setup_time = seconds(start);
  start = std::chrono::steady_clock::now();

  const i_t major = hyper_params.major_iteration;
  for (i_t total = 0;; total++) {
    bool restarted = false;
    const bool is_major = total % major == 0;
    if (is_major || total % conditional_major<i_t>(total) == 0) {
      unscale_solution();
      // As in cuOpt, the criteria are ignored in the first two iterations
      const bool done = converged() && total > 1;
      if (done || total >= max_iterations) {
        result.optimal = done;
        result.iterations = total;
        break;
      }
      scale_solution();
      if (is_major && should_restart(total)) {
        restart();
        restarted = true;
        result.restarts++;
      }
    }

    const bool fixed_error = (total + 1) % major == 0 || restarted;
    take_step(fixed_error || (total + 2) % conditional_major<i_t>(total + 2) == 0);
    if (fixed_error) compute_fixed_error(restarted);

    age++;
    elementwise(restart_age.data(), restart_age.data(), 1, [] __device__(i_t k) { return k + 1; });
  }

  CHECK(hipDeviceSynchronize());
  result.loop_time = seconds(start);
  result.primal_objective = primal_objective.element(0);
  result.dual_objective = dual_objective.element(0);
  return result;
}

int main(int argc, char* argv[])
{
  if (argc != 4 && argc != 5) {
    printf("Usage: %s <number of assets> <number of scenarios> <repeat> [tolerance]\n", argv[0]);
    return 1;
  }
  const int num_assets = atoi(argv[1]);
  const int num_scen = atoi(argv[2]);
  const int repeat = atoi(argv[3]);
  const double tol = argc == 5 ? atof(argv[4]) : 1e-4;
  // The weight of one asset and cash are at most 0.6 and 0.2, so at least two assets
  // are needed for a sum of one. The number of nonzeros is stored in an int.
  if (num_assets < 2 || num_scen < 1 || repeat < 1 || !(tol > 0) ||
      (num_assets + 2.0) * num_scen + 6.0 * num_assets + 1 > std::numeric_limits<int>::max()) {
    printf("Invalid argument\n");
    return 1;
  }
  const int max_iterations = 200000;

  const lp_t lp = make_cvar_problem(num_assets, num_scen);
  printf("Mean-CVaR problem: %d assets, %d scenarios\n", num_assets, num_scen);
  printf("%d constraints, %d variables, %zu nonzeros, tolerance %g\n", lp.A.rows, lp.A.cols,
         lp.A.values.size(), tol);

  handle_t h;
  problem_t problem(h, lp);

  result_t result;
  bool optimal = true;  // in every solve
  double setup_time = 0, loop_time = 0;
  std::vector<double> x, y;
  // The first solve is a warm-up
  for (int i = 0; i <= repeat; i++) {
    problem_t scaled(h, lp);
    pdlp_solver_t solver(h, problem, scaled, tol);
    result = solver.solve(max_iterations);
    optimal = optimal && result.optimal;
    if (i > 0) {
      setup_time += result.setup_time;
      loop_time += result.loop_time;
    }
    if (i == repeat) {
      x = solver.primal();
      y = solver.dual();
    }
  }

  printf("%s after %d iterations and %d restarts\n",
         optimal ? "Optimal" : "Not converged", result.iterations, result.restarts);
  printf("Device: primal objective %.8e, dual objective %.8e\n", result.primal_objective,
         result.dual_objective);
  printf("Average time of scaling and step size: %f (ms)\n", setup_time * 1e3 / repeat);
  printf("Average time of iterations: %f (ms)\n", loop_time * 1e3 / repeat);
  printf("Average time per iteration: %f (us)\n",
         loop_time * 1e6 / repeat / std::max(result.iterations, 1));
  printf("Average solve time: %f (ms)\n", (setup_time + loop_time) * 1e3 / repeat);

  const bool ok = verify(lp, x, y, tol) && optimal;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
