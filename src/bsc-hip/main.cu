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
#include <hip/hip_runtime.h>

#include "kernels.h"
#include "reference.h"
#include "utils.h"

#define CHECK(call)                                                                  \
  do {                                                                               \
    hipError_t err_ = (call);                                                        \
    if (err_ != hipSuccess) {                                                        \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err_), __FILE__,  \
              __LINE__);                                                             \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)

template <typename T>
T *DeviceCopy(const std::vector<T> &h) {
  T *d = nullptr;
  if (h.empty()) return d;
  CHECK(hipMalloc(&d, h.size() * sizeof(T)));
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template <typename T>
T *DeviceZeros(size_t count) {
  T *d = nullptr;
  if (count == 0) return d;
  CHECK(hipMalloc(&d, count * sizeof(T)));
  CHECK(hipMemset(d, 0, count * sizeof(T)));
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

  hipStream_t stream;
  CHECK(hipStreamCreate(&stream));

  const Args args{d_panels, d_below_rows, d_runs,     d_relmap,     d_perm,
                  nullptr,  d_original,   d_factor,   d_diagonal,   d_work,
                  d_solution, d_accumulator, d_counter, d_failure};

  // The numeric phase of BlockSparseCholeskySolver::SolveStoredMatrix().
  auto solve = [&]() {
    cunls::PermuteKernel<<<cunls::Blocks(n), cunls::kThreads, 0, stream>>>(
        n, d_perm, d_rhs, d_work, d_diagonal_slot, d_factor, d_original);
    for (const auto &launch : plan.program) {
      const bool warp = launch.warp_width != 0;
      const dim3 grid(warp ? cunls::WarpBlocks(launch.num_tasks) : launch.num_tasks);
      const dim3 threads(warp ? 32 * cunls::kWarpsPerBlock : cunls::kThreads);
      cunls::KernelOf(launch)<<<grid, threads, 0, stream>>>(args, d_tasks + launch.first_task,
                                                            launch.num_tasks);
    }
    cunls::UnpermuteKernel<<<cunls::Blocks(n), cunls::kThreads, 0, stream>>>(n, d_perm, d_solution,
                                                                             d_result);
    CHECK(hipGetLastError());
  };

  // Each solve factors a fresh copy of the assembled matrix (the factorization is in place).
  const size_t factor_bytes = plan.factor_size * sizeof(float);
  constexpr int kWarmup = 100;  // untimed warm-up solves before the `repeat` timed ones
  double total_us = 0.0;
  std::vector<float> x_first(n);  // the result of the very first (warm-up) solve
  for (int i = -kWarmup; i < repeat; ++i) {
    CHECK(hipMemcpyAsync(d_factor, d_assembled, factor_bytes, hipMemcpyDeviceToDevice, stream));
    CHECK(hipStreamSynchronize(stream));
    auto start = std::chrono::steady_clock::now();
    solve();
    CHECK(hipStreamSynchronize(stream));
    auto end = std::chrono::steady_clock::now();
    if (i >= 0) total_us += std::chrono::duration<double, std::micro>(end - start).count();
    if (i == -kWarmup) {
      CHECK(hipMemcpy(x_first.data(), d_result, n * sizeof(float), hipMemcpyDeviceToHost));
    }
  }
  printf("Average execution time of the factorization and solve: %.3f (us)\n", total_us / repeat);

  std::vector<float> x(n), accumulator(n);
  std::vector<int> counter(np);
  int failure = 0;
  CHECK(hipMemcpy(x.data(), d_result, n * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(accumulator.data(), d_accumulator, n * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(counter.data(), d_counter, np * sizeof(int), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(&failure, d_failure, sizeof(int), hipMemcpyDeviceToHost));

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

  CHECK(hipStreamDestroy(stream));
  CHECK(hipFree(d_perm));
  CHECK(hipFree(d_panels));
  CHECK(hipFree(d_below_rows));
  CHECK(hipFree(d_runs));
  CHECK(hipFree(d_tasks));
  CHECK(hipFree(d_relmap));
  CHECK(hipFree(d_assembled));
  CHECK(hipFree(d_diagonal_slot));
  CHECK(hipFree(d_rhs));
  CHECK(hipFree(d_factor));
  CHECK(hipFree(d_diagonal));
  CHECK(hipFree(d_original));
  CHECK(hipFree(d_work));
  CHECK(hipFree(d_solution));
  CHECK(hipFree(d_accumulator));
  CHECK(hipFree(d_counter));
  CHECK(hipFree(d_failure));
  CHECK(hipFree(d_result));
  return ok ? 0 : 1;
}
