// Assembly of the normal equations H = J^T J, b = -J^T r from per-factor Jacobian blocks
// one warp per factor contracts its Jacobian in shared memory
// and scatters H_f and b_f into the Hessian with atomics, in scalar CSR or block (BSR) storage.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>

#include "kernels.h"
#include "reference.h"
#include "utils.h"

template <typename T>
T *DeviceCopy(sycl::queue &q, const std::vector<T> &h) {
  T *d = nullptr;
  if (h.empty()) return d;
  d = sycl::malloc_device<T>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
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

// Launches the assembly kernel of one batch, for sub-groups of SG work-items.
template <int SG, bool kBlockStorage>
void LaunchAssembly(sycl::queue &q, const DeviceBatch &d, int block_size, const int *d_row_offsets,
                    float *d_values, float *d_rhs) {
  const size_t threads = d.warps * cunls::kWarpSize;
  const size_t grid = (d.num_factors + d.warps - 1) / d.warps;
  q.submit([&](sycl::handler &cgh) {
    // A byte arena (16-byte aligned through the int4 elements) holds the int tables and the
    // float staging data.
    sycl::local_accessor<sycl::int4, 1> s_arena(sycl::range<1>((d.shared_bytes + 15) / 16), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(grid * threads, threads),
        [=, d = d](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
          cunls::AssembleBlockHessianKernel<kBlockStorage>(
              it, d.num_factors, d.residual_dim, d.tangent_dim, d.num_blocks, block_size,
              d.jacobians, d.residuals, d.block_of_col, d.offset_in_block, d.tile_of_col,
              d.sub_of_col, d.triangular_pairs, d.factor_cols, d.write_offsets, d_row_offsets,
              d_values, d_rhs, reinterpret_cast<unsigned char *>(
                  s_arena.get_multi_ptr<sycl::access::decorated::no>().get()));
        });
  });
}

// Assembles H and b into `values` and `rhs` (BlockHessianAssembler::Assemble()) `repeat`
// times; returns the average time of the assembly kernels.
template <bool kBlockStorage>
double Assemble(sycl::queue &q, int sub_group_size, const FactorGraph &g, const HessianPattern &h,
                int repeat, std::vector<float> &values, std::vector<float> &rhs) {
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
    d.jacobians = DeviceCopy(q, b.jacobians);
    d.residuals = DeviceCopy(q, b.residuals);
    d.block_of_col = DeviceCopy(q, t.block_of_col);
    d.offset_in_block = DeviceCopy(q, t.offset_in_block);
    d.tile_of_col = DeviceCopy(q, t.tile_of_col);
    d.sub_of_col = DeviceCopy(q, t.sub_of_col);
    d.triangular_pairs = DeviceCopy(q, t.triangular_pairs);
    d.factor_cols = DeviceCopy(q, h.factor_cols[i]);
    d.write_offsets = DeviceCopy(q, h.write_offsets[i]);
    d.warps = PickWarpsPerBlock(b.residual_dim, b.tangent_dim, b.num_blocks,
                                cunls::kMaxWarpsPerBlock, cunls::kMaxSharedBytes, d.shared_bytes);
    if (d.warps < 1) {
      fprintf(stderr, "The factors of batch %s are too large for shared-memory assembly\n", b.name);
      exit(1);
    }
    batches.push_back(d);
  }
  int *d_row_offsets = DeviceCopy(q, h.row_offsets);
  float *d_values = sycl::malloc_device<float>(h.num_values, q);
  float *d_rhs = sycl::malloc_device<float>(g.num_cols, q);

  constexpr int kWarmup = 100;  // untimed warm-up assemblies before the `repeat` timed ones
  double total_us = 0.0;
  for (int i = -kWarmup; i < repeat; ++i) {
    q.memset(d_values, 0, h.num_values * sizeof(float));
    q.memset(d_rhs, 0, g.num_cols * sizeof(float));
    q.wait();
    auto start = std::chrono::steady_clock::now();
    for (const DeviceBatch &d : batches) {
      if (sub_group_size == 64) {
        LaunchAssembly<64, kBlockStorage>(q, d, block_size, d_row_offsets, d_values, d_rhs);
      } else {
        LaunchAssembly<32, kBlockStorage>(q, d, block_size, d_row_offsets, d_values, d_rhs);
      }
    }
    q.wait();
    auto end = std::chrono::steady_clock::now();
    if (i >= 0) total_us += std::chrono::duration<double, std::micro>(end - start).count();
  }

  values.resize(h.num_values);
  rhs.resize(g.num_cols);
  q.memcpy(values.data(), d_values, h.num_values * sizeof(float));
  q.memcpy(rhs.data(), d_rhs, g.num_cols * sizeof(float));
  q.wait();
  for (DeviceBatch &d : batches) {
    for (void *p : {(void *)d.jacobians, (void *)d.residuals, (void *)d.block_of_col,
                    (void *)d.offset_in_block, (void *)d.tile_of_col, (void *)d.sub_of_col,
                    (void *)d.triangular_pairs, (void *)d.factor_cols, (void *)d.write_offsets}) {
      sycl::free(p, q);
    }
  }
  sycl::free(d_row_offsets, q);
  sycl::free(d_values, q);
  sycl::free(d_rhs, q);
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

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif
  // The kernel needs sub-groups of 32 or 64: take the device's largest size.
  const auto sg_sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  const int sub_group_size = *std::max_element(sg_sizes.begin(), sg_sizes.end());
  if (sub_group_size != 32 && sub_group_size != 64) {
    printf("Error: the device's largest sub-group size is %d; the kernel needs 32 or 64\n",
           sub_group_size);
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

  double time = Assemble<false>(q, sub_group_size, g, csr, repeat, values, rhs);
  printf("Average execution time of the CSR assembly: %.3f (us)\n", time);
  ok = reference(g, csr, ref) == 0 && ok;
  ok = verify("CSR", values, rhs, ref) && ok;

  time = Assemble<true>(q, sub_group_size, g, bsr, repeat, values, rhs);
  printf("Average execution time of the BSR assembly: %.3f (us)\n", time);
  ok = reference(g, bsr, ref) == 0 && ok;
  ok = verify("BSR", values, rhs, ref) && ok;

  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
