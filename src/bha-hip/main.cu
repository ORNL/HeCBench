// Assembly of the normal equations H = J^T J, b = -J^T r from per-factor Jacobian blocks
// one warp per factor contracts its Jacobian in shared memory
// and scatters H_f and b_f into the Hessian with atomics, in scalar CSR or block (BSR) storage.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <hip/hip_runtime.h>

#include "kernels.h"
#include "reference.h"
#include "utils.h"

#define CHECK(call)                                                                      \
  do {                                                                                   \
    hipError_t err_ = (call);                                                            \
    if (err_ != hipSuccess) {                                                            \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err_), __FILE__,      \
              __LINE__);                                                                 \
      exit(1);                                                                           \
    }                                                                                    \
  } while (0)

template <typename T>
T *DeviceCopy(const std::vector<T> &h) {
  T *d = nullptr;
  if (h.empty()) return d;
  CHECK(hipMalloc(&d, h.size() * sizeof(T)));
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

// The device data of one residual batch.
struct DeviceBatch {
  int num_factors, residual_dim, tangent_dim, num_blocks;
  float *jacobians, *residuals;
  int *block_of_col, *offset_in_block, *tile_of_col, *sub_of_col, *triangular_pairs;
  int *factor_cols, *write_offsets;
  int warps;
  size_t shared_bytes;
};

// Assembles H and b into `values` and `rhs` (BlockHessianAssembler::Assemble()) `repeat`
// times; returns the average time of the assembly kernels.
template <bool kBlockStorage>
double Assemble(const FactorGraph &g, const HessianPattern &h, int repeat,
                std::vector<float> &values, std::vector<float> &rhs) {
  const int block_size = h.unit;
  std::vector<DeviceBatch> batches;
  for (size_t i = 0; i < g.batches.size(); ++i) {
    const ResidualBatch &b = g.batches[i];
    const BatchTables t = BuildTables(b, block_size);
    DeviceBatch d;
    d.num_factors = b.num_factors;
    d.residual_dim = b.residual_dim;
    d.tangent_dim = b.tangent_dim;
    d.num_blocks = b.num_blocks;
    d.jacobians = DeviceCopy(b.jacobians);
    d.residuals = DeviceCopy(b.residuals);
    d.block_of_col = DeviceCopy(t.block_of_col);
    d.offset_in_block = DeviceCopy(t.offset_in_block);
    d.tile_of_col = DeviceCopy(t.tile_of_col);
    d.sub_of_col = DeviceCopy(t.sub_of_col);
    d.triangular_pairs = DeviceCopy(t.triangular_pairs);
    d.factor_cols = DeviceCopy(h.factor_cols[i]);
    d.write_offsets = DeviceCopy(h.write_offsets[i]);
    d.warps = PickWarpsPerBlock(b.residual_dim, b.tangent_dim, b.num_blocks,
                                cunls::kMaxWarpsPerBlock, cunls::kMaxSharedBytes, d.shared_bytes);
    if (d.warps < 1) {
      fprintf(stderr, "The factors of batch %s are too large for shared-memory assembly\n", b.name);
      exit(1);
    }
    batches.push_back(d);
  }
  int *d_row_offsets = DeviceCopy(h.row_offsets);
  float *d_values = nullptr, *d_rhs = nullptr;
  CHECK(hipMalloc(&d_values, h.num_values * sizeof(float)));
  CHECK(hipMalloc(&d_rhs, g.num_cols * sizeof(float)));

  constexpr int kWarmup = 100;  // untimed warm-up assemblies before the `repeat` timed ones
  double total_us = 0.0;
  for (int i = -kWarmup; i < repeat; ++i) {
    CHECK(hipMemset(d_values, 0, h.num_values * sizeof(float)));
    CHECK(hipMemset(d_rhs, 0, g.num_cols * sizeof(float)));
    CHECK(hipDeviceSynchronize());
    auto start = std::chrono::steady_clock::now();
    for (const DeviceBatch &d : batches) {
      const int threads = d.warps * cunls::kWarpSize;
      const int grid = (d.num_factors + d.warps - 1) / d.warps;
      cunls::AssembleBlockHessianKernel<kBlockStorage><<<grid, threads, d.shared_bytes>>>(
          d.num_factors, d.residual_dim, d.tangent_dim, d.num_blocks, block_size, d.jacobians,
          d.residuals, d.block_of_col, d.offset_in_block, d.tile_of_col, d.sub_of_col,
          d.triangular_pairs, d.factor_cols, d.write_offsets, d_row_offsets, d_values, d_rhs);
      CHECK(hipGetLastError());
    }
    CHECK(hipDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();
    if (i >= 0) total_us += std::chrono::duration<double, std::micro>(end - start).count();
  }

  values.resize(h.num_values);
  rhs.resize(g.num_cols);
  CHECK(hipMemcpy(values.data(), d_values, h.num_values * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(rhs.data(), d_rhs, g.num_cols * sizeof(float), hipMemcpyDeviceToHost));
  for (DeviceBatch &d : batches) {
    for (void *p : {(void *)d.jacobians, (void *)d.residuals, (void *)d.block_of_col,
                    (void *)d.offset_in_block, (void *)d.tile_of_col, (void *)d.sub_of_col,
                    (void *)d.triangular_pairs, (void *)d.factor_cols, (void *)d.write_offsets}) {
      CHECK(hipFree(p));
    }
  }
  CHECK(hipFree(d_row_offsets));
  CHECK(hipFree(d_values));
  CHECK(hipFree(d_rhs));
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
