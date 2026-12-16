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
#include <omp.h>

#include "kernels.h"
#include "reference.h"
#include "utils.h"

static int device_id, host_id;

template <typename T>
T *DeviceAlloc(size_t count) {
  if (count == 0) return nullptr;
  T *d = static_cast<T *>(omp_target_alloc(count * sizeof(T), device_id));
  if (d == nullptr) {
    fprintf(stderr, "omp_target_alloc of %zu bytes failed\n", count * sizeof(T));
    exit(1);
  }
  return d;
}

template <typename T>
T *DeviceCopy(const std::vector<T> &h) {
  T *d = DeviceAlloc<T>(h.size());
  if (d != nullptr) omp_target_memcpy(d, h.data(), h.size() * sizeof(T), 0, 0, device_id, host_id);
  return d;
}

template <typename T>
T *DeviceZeros(size_t count) {
  return DeviceCopy(std::vector<T>(count, T(0)));
}

template <typename T>
void DeviceToHost(T *h, const T *d, size_t count) {
  omp_target_memcpy(h, d, count * sizeof(T), 0, 0, host_id, device_id);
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
  device_id = omp_get_default_device();
  host_id = omp_get_initial_device();

  const SparseSystem a = MakeGridSystem(nx, ny, block, batch, 123);
  const Setup setup = Analyze(a);
  const CholeskyPlan &plan = setup.plan;
  PrintPlan(a, plan);
  const int n = plan.n;
  const size_t np = plan.panels.size();

  using cunls::Args;
  int *d_perm = DeviceCopy(plan.perm);
  CholeskyPlan::Panel *d_panels = DeviceCopy(plan.panels);
  int *d_below_rows = DeviceCopy(plan.below_rows);
  CholeskyPlan::Run *d_runs = DeviceCopy(plan.runs);
  CholeskyPlan::Task *d_tasks = DeviceCopy(plan.tasks);
  int *d_relmap = DeviceCopy(setup.relmap);
  float *d_assembled = DeviceCopy(setup.factor);
  int64_t *d_diagonal_slot = DeviceCopy(setup.diagonal_slot);
  float *d_rhs = DeviceCopy(a.rhs);
  float *d_factor = DeviceZeros<float>(plan.factor_size);
  float *d_diagonal = DeviceZeros<float>(plan.diagonal_size);
  float *d_original = DeviceZeros<float>(n);
  float *d_work = DeviceZeros<float>(n);
  float *d_solution = DeviceZeros<float>(n);
  float *d_accumulator = DeviceZeros<float>(n);  // zero between solves (the kernels reset it)
  int *d_counter = DeviceZeros<int>(np);         // zero between solves (the kernels reset it)
  int *d_failure = DeviceZeros<int>(1);
  float *d_result = DeviceZeros<float>(n);

  const Args args{d_panels, d_below_rows, d_runs,     d_relmap,     d_perm,
                  nullptr,  d_original,   d_factor,   d_diagonal,   d_work,
                  d_solution, d_accumulator, d_counter, d_failure};
  // The kernels read the arguments from device memory rather than taking a copy per team.
  Args *d_args = DeviceCopy(std::vector<Args>{args});

  // The numeric phase of BlockSparseCholeskySolver::SolveStoredMatrix().
  auto solve = [&]() {
    cunls::PermuteKernel(n, d_perm, d_rhs, d_work, d_diagonal_slot, d_factor, d_original);
    for (const auto &launch : plan.program) {
      cunls::LaunchProgramStep(launch, d_args, d_tasks);
    }
    cunls::UnpermuteKernel(n, d_perm, d_solution, d_result);
  };

  // Each solve factors a fresh copy of the assembled matrix (the factorization is in place).
  const size_t factor_bytes = plan.factor_size * sizeof(float);
  constexpr int kWarmup = 100;  // untimed warm-up solves before the `repeat` timed ones
  double total_us = 0.0;
  std::vector<float> x_first(n);  // the result of the very first (warm-up) solve
  for (int i = -kWarmup; i < repeat; ++i) {
    omp_target_memcpy(d_factor, d_assembled, factor_bytes, 0, 0, device_id, device_id);
    auto start = std::chrono::steady_clock::now();
    solve();
    auto end = std::chrono::steady_clock::now();
    if (i >= 0) total_us += std::chrono::duration<double, std::micro>(end - start).count();
    if (i == -kWarmup) DeviceToHost(x_first.data(), d_result, n);
  }
  printf("Average execution time of the factorization and solve: %.3f (us)\n", total_us / repeat);

  std::vector<float> x(n), accumulator(n);
  std::vector<int> counter(np);
  int failure = 0;
  DeviceToHost(x.data(), d_result, n);
  DeviceToHost(accumulator.data(), d_accumulator, n);
  DeviceToHost(counter.data(), d_counter, np);
  DeviceToHost(&failure, d_failure, 1);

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
                  (void *)d_failure, (void *)d_result, (void *)d_diagonal_slot,
                  (void *)d_args}) {
    if (p != nullptr) omp_target_free(p, device_id);
  }
  return ok ? 0 : 1;
}
