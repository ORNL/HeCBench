// Block-sparse supernodal Cholesky factorization and solve
//
// The symbolic phase (ordering, supernodes, panels, level schedule) runs once on the host; the
// numeric phase, timed here, runs the plan's program of factor, update and backward kernels
// level by level on the device, as SolveStoredMatrix() does.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>

#include "kernels.h"
#include "reference.h"
#include "utils.h"

template <typename T>
T *DeviceCopy(sycl::queue &q, const std::vector<T> &h) {
  if (h.empty()) return nullptr;
  T *d = sycl::malloc_device<T>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(T));
  return d;
}

template <typename T>
T *DeviceZeros(sycl::queue &q, size_t count) {
  if (count == 0) return nullptr;
  T *d = sycl::malloc_device<T>(count, q);
  q.memset(d, 0, count * sizeof(T));
  return d;
}

int main(int argc, char *argv[]) {
  if (argc != 6) {
    printf("Usage: %s <grid width> <grid height> <block size> <number of grids> <repeat>\n",
           argv[0]);
    return 1;
  }
  const int nx = atoi(argv[1]);
  const int ny = atoi(argv[2]);
  const int block = atoi(argv[3]);
  const int batch = atoi(argv[4]);
  const int repeat = atoi(argv[5]);
  if (nx < 1 || ny < 1 || block < 1 || batch < 1 || repeat < 1) {
    printf("Error: the arguments must be positive\n");
    return 1;
  }

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif
  const int sub_group_size = cunls::SelectSubGroupSize(q);
  if (sub_group_size != 32 && sub_group_size != 64) {
    printf("Error: the device's largest sub-group size is %d; the kernels need 32 or 64\n",
           sub_group_size);
    return 1;
  }

  const SparseSystem a = MakeGridSystem(nx, ny, block, batch, 123);
  const Setup setup = Analyze(a);
  const CholeskyPlan &plan = setup.plan;
  PrintPlan(a, plan);
  const int n = plan.n;
  const size_t np = plan.panels.size();

  using cunls::Args;
  int *d_perm = DeviceCopy(q, plan.perm);
  CholeskyPlan::Panel *d_panels = DeviceCopy(q, plan.panels);
  int *d_below_rows = DeviceCopy(q, plan.below_rows);
  CholeskyPlan::Run *d_runs = DeviceCopy(q, plan.runs);
  CholeskyPlan::Task *d_tasks = DeviceCopy(q, plan.tasks);
  int *d_relmap = DeviceCopy(q, setup.relmap);
  float *d_assembled = DeviceCopy(q, setup.factor);
  int64_t *d_diagonal_slot = DeviceCopy(q, setup.diagonal_slot);
  float *d_rhs = DeviceCopy(q, a.rhs);
  float *d_factor = DeviceZeros<float>(q, plan.factor_size);
  float *d_diagonal = DeviceZeros<float>(q, plan.diagonal_size);
  float *d_original = DeviceZeros<float>(q, n);
  float *d_work = DeviceZeros<float>(q, n);
  float *d_solution = DeviceZeros<float>(q, n);
  float *d_accumulator = DeviceZeros<float>(q, n);  // zero between solves (the kernels reset it)
  int *d_counter = DeviceZeros<int>(q, np);         // zero between solves (the kernels reset it)
  int *d_failure = DeviceZeros<int>(q, 1);
  float *d_result = DeviceZeros<float>(q, n);

  const Args args{d_panels, d_below_rows, d_runs,     d_relmap,     d_perm,
                  nullptr,  d_original,   d_factor,   d_diagonal,   d_work,
                  d_solution, d_accumulator, d_counter, d_failure};

  const sycl::nd_range<1> vector_range(cunls::Blocks(n) * cunls::kThreads, cunls::kThreads);

  // The numeric phase of BlockSparseCholeskySolver::SolveStoredMatrix().
  auto solve = [&]() {
    q.parallel_for(vector_range, [=](sycl::nd_item<1> it) {
      cunls::PermuteKernel(it, n, d_perm, d_rhs, d_work, d_diagonal_slot, d_factor, d_original);
    });
    for (const auto &launch : plan.program) {
      cunls::LaunchProgramStep(q, sub_group_size, launch, args, d_tasks);
    }
    q.parallel_for(vector_range, [=](sycl::nd_item<1> it) {
      cunls::UnpermuteKernel(it, n, d_perm, d_solution, d_result);
    });
  };

  // Each solve factors a fresh copy of the assembled matrix (the factorization is in place).
  const size_t factor_bytes = plan.factor_size * sizeof(float);
  constexpr int kWarmup = 100;  // untimed warm-up solves before the `repeat` timed ones
  double total_us = 0.0;
  std::vector<float> x_first(n);  // the result of the very first (warm-up) solve
  for (int i = -kWarmup; i < repeat; ++i) {
    q.memcpy(d_factor, d_assembled, factor_bytes).wait();
    auto start = std::chrono::steady_clock::now();
    solve();
    q.wait();
    auto end = std::chrono::steady_clock::now();
    if (i >= 0) total_us += std::chrono::duration<double, std::micro>(end - start).count();
    if (i == -kWarmup) q.memcpy(x_first.data(), d_result, n * sizeof(float)).wait();
  }
  printf("Average execution time of the factorization and solve: %.3f (us)\n", total_us / repeat);

  std::vector<float> x(n), accumulator(n);
  std::vector<int> counter(np);
  int failure = 0;
  q.memcpy(x.data(), d_result, n * sizeof(float));
  q.memcpy(accumulator.data(), d_accumulator, n * sizeof(float));
  q.memcpy(counter.data(), d_counter, np * sizeof(int));
  q.memcpy(&failure, d_failure, sizeof(int));
  q.wait();

  // The first and the last solve must both match the host reference, and the state the kernels
  // reset between solves must be clean.
  std::vector<double> x_ref;
  bool ok = reference(a, plan, setup.factor, x_ref);
  if (ok) {
    ok = verify_reference(a, x_ref);
    ok = verify_solution("First solve", a, x_first, x_ref) && ok;
    ok = verify_solution("Last solve", a, x, x_ref) && ok;
  } else {
    printf("Host reference: non-positive pivot\n");
  }
  ok = verify_clean_state(failure, counter, accumulator) && ok;
  printf("%s\n", ok ? "PASS" : "FAIL");

  for (void *p : {(void *)d_perm, (void *)d_panels, (void *)d_below_rows, (void *)d_runs,
                  (void *)d_tasks, (void *)d_relmap, (void *)d_assembled, (void *)d_rhs,
                  (void *)d_factor, (void *)d_diagonal, (void *)d_original, (void *)d_work,
                  (void *)d_solution, (void *)d_accumulator, (void *)d_counter,
                  (void *)d_failure, (void *)d_result, (void *)d_diagonal_slot}) {
    sycl::free(p, q);
  }
  return ok ? 0 : 1;
}
