// Assembly of the normal equations H = J^T J, b = -J^T r from per-factor Jacobian blocks
// (OpenMP target offload): a work-item per entry of H and b gathers the contributions of the
// factors that touch it, in scalar CSR or block (BSR) storage; no atomics, no barriers.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

#include "kernels.h"
#include "reference.h"
#include "utils.h"

static int device_id;

template <typename T>
T *DeviceAlloc(size_t count) {
  T *d = static_cast<T *>(omp_target_alloc(count * sizeof(T), device_id));
  if (d == nullptr) {
    fprintf(stderr, "omp_target_alloc of %zu bytes failed\n", count * sizeof(T));
    exit(1);
  }
  return d;
}

template <typename T>
T *DeviceCopy(const std::vector<T> &h) {
  T *d = nullptr;
  if (h.empty()) return d;
  d = DeviceAlloc<T>(h.size());
  omp_target_memcpy(d, h.data(), h.size() * sizeof(T), 0, 0, device_id, omp_get_initial_device());
  return d;
}

template <typename T>
void DeviceToHost(std::vector<T> &h, const T *d) {
  omp_target_memcpy(h.data(), d, h.size() * sizeof(T), 0, 0, omp_get_initial_device(), device_id);
}

// cudaMemset(d, 0, count * sizeof(float)).
void DeviceZero(float *d, size_t count) {
  #pragma omp target teams distribute parallel for thread_limit(cunls::kThreads) is_device_ptr(d)
  for (size_t i = 0; i < count; i++) d[i] = 0.f;
}

// Assembles the block pairs of one class (and, for diagonal pairs, b) with the kernel
// specialized for its width.
template <bool kBlockStorage, bool kDiagonal>
void LaunchClass(const cunls::PairClass &c, int block_size, const float *jacobians,
                 const float *residuals, const cunls::Contribution *contribs, const int *pair_col,
                 const int *pair_offset, const int *pair_contrib, const int *row_offsets,
                 float *values, float *rhs) {
  auto launch = [&](auto kernel) {
    kernel(c.rows, c.cols, c.first, c.count, block_size, jacobians, residuals, contribs, pair_col,
           pair_offset, pair_contrib, row_offsets, values, rhs);
  };
  if (c.cols == 3) {
    launch(cunls::GatherHessian<kBlockStorage, kDiagonal, 3>);
  } else if (c.cols == 6) {
    launch(cunls::GatherHessian<kBlockStorage, kDiagonal, 6>);
  } else {
    launch(cunls::GatherHessian<kBlockStorage, kDiagonal, 0>);
  }
}

// Assembles H and b into `values` and `rhs` (BlockHessianAssembler::Assemble()) `repeat`
// times; returns the average time of the assembly kernels.
template <bool kBlockStorage>
double Assemble(const FactorGraph &g, const HessianPattern &h, int repeat,
                std::vector<float> &values, std::vector<float> &rhs) {
  const int block_size = h.unit;
  // The gather lists depend on the graph's structure only (built once, like the scatter maps).
  const cunls::GatherPlan plan = cunls::BuildGatherPlan(g, h);
  for (const cunls::PairClass &c : plan.classes) {
    if (static_cast<size_t>(c.count) * c.rows > 0x7fffffff) {
      fprintf(stderr, "Too many work-items for a 32-bit index\n");
      exit(1);
    }
  }
  float *d_jacobians = DeviceCopy(plan.jacobians);
  float *d_residuals = DeviceCopy(plan.residuals);
  cunls::Contribution *d_contribs = DeviceCopy(plan.contribs);
  int *d_pair_col = DeviceCopy(plan.pair_col);
  int *d_pair_offset = DeviceCopy(plan.pair_offset);
  int *d_pair_contrib = DeviceCopy(plan.pair_contrib);
  int *d_row_offsets = DeviceCopy(h.row_offsets);
  float *d_values = DeviceAlloc<float>(h.num_values);
  float *d_rhs = DeviceAlloc<float>(g.num_cols);

  constexpr int kWarmup = 100;  // untimed warm-up assemblies before the `repeat` timed ones
  double total_us = 0.0;
  for (int i = -kWarmup; i < repeat; ++i) {
    DeviceZero(d_values, h.num_values);
    DeviceZero(d_rhs, g.num_cols);
    auto start = std::chrono::steady_clock::now();
    for (const cunls::PairClass &c : plan.classes) {
      auto launch = c.diagonal ? LaunchClass<kBlockStorage, true>
                               : LaunchClass<kBlockStorage, false>;
      launch(c, block_size, d_jacobians, d_residuals, d_contribs, d_pair_col, d_pair_offset,
             d_pair_contrib, d_row_offsets, d_values, d_rhs);
    }
    auto end = std::chrono::steady_clock::now();
    if (i >= 0) total_us += std::chrono::duration<double, std::micro>(end - start).count();
  }

  values.resize(h.num_values);
  rhs.resize(g.num_cols);
  DeviceToHost(values, d_values);
  DeviceToHost(rhs, d_rhs);
  for (void *p : {(void *)d_jacobians, (void *)d_residuals, (void *)d_contribs, (void *)d_pair_col,
                  (void *)d_pair_offset, (void *)d_pair_contrib, (void *)d_row_offsets,
                  (void *)d_values, (void *)d_rhs}) {
    omp_target_free(p, device_id);
  }
  return total_us / repeat;
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    printf("Usage: %s <poses> <landmarks> <observations per landmark> <repeat>\n", argv[0]);
    return 1;
  }
  const int poses = atoi(argv[1]);
  const int landmarks = atoi(argv[2]);
  const int observations = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
  if (poses < 2 || landmarks < 1 || observations < 1 || observations > poses || repeat < 1) {
    printf("Error: expected poses >= 2, landmarks >= 1, 1 <= observations <= poses, repeat >= 1\n");
    return 1;
  }

  device_id = omp_get_default_device();

  const FactorGraph g = MakeBundleAdjustment(poses, landmarks, observations, 123);
  const HessianPattern csr = BuildPattern(g, 1);
  const HessianPattern bsr = BuildPattern(g, 3);
  PrintProblem(g, csr, bsr);

  // The host data the device results are judged by: the scatter maps and the reference itself.
  bool ok = validate_host(g, csr, bsr);
  std::vector<float> values, rhs;
  Reference ref;

  double time = Assemble<false>(g, csr, repeat, values, rhs);
  printf("Average execution time of the CSR assembly: %.3f (us)\n", time);
  ok = reference(g, csr, ref) == 0 && ok;
  ok = verify("CSR", values, rhs, ref) && ok;

  time = Assemble<true>(g, bsr, repeat, values, rhs);
  printf("Average execution time of the BSR assembly: %.3f (us)\n", time);
  ok = reference(g, bsr, ref) == 0 && ok;
  ok = verify("BSR", values, rhs, ref) && ok;

  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
