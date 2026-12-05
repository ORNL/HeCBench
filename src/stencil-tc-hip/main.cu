// Stencil computation on Matrix Cores
//
// Each block computes a 64x64 output tile of one plane with 4 wavefronts; each
// wavefront owns a 32x32 sub-tile (2x2 fragments of 16x16). A 2D/3D stencil of
// radius r is decomposed into banded 16x16 matrices (one per plane offset dz,
// row offset dy and 16-column window), so every term becomes an fp16 MMA
// (16x16x16) with fp32 accumulation. Baseline: a shared-memory tiled kernel
// (HIP threads) that uses the same arithmetic. Optionally (-DUSE_MIOPEN, make
// MIOPEN=yes) the stencil is also run as a single-channel MIOpen convolution
// (cross-correlation with the dense weight cube, fp16 in/out) for comparison.
//
// Usage: ./main <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> <repeat> <verify 0|1>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <iostream>
#include <rocwmma/rocwmma.hpp>
#include <vector>
#ifdef USE_MIOPEN
#include <miopen/miopen.h>
#endif

typedef half fp16;
namespace wmma = rocwmma;

#include "reference.h"

#define CHECK_HIP_ERROR(call)                                                  \
  do {                                                                         \
    hipError_t status_ = (call);                                               \
    if (status_ != hipSuccess) {                                               \
      fprintf(stderr, "HIP error: '%s'(%d) at %s:%d\n",                        \
              hipGetErrorString(status_), status_, __FILE__, __LINE__);        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// Tensor-core block tile: 64x64 outputs, computed by 4 wavefronts (2x2), each
// owning a 32x32 sub-tile (2x2 fragments of 16x16). Shared-memory halo tile:
// (64 + 2r) rows x 96 columns = 16 halo + 64 outputs + 16 halo, a multiple of 16
// so every fragment pointer stays 32-byte aligned.
constexpr int TC_BLOCK = 64;
constexpr int TC_WARPS = 4;
constexpr int TILE_ROWS_MAX = TC_BLOCK + 2 * MAX_R;
constexpr int TILE_COLS = TC_BLOCK + 2 * TC_TILE;

// Tensor-core kernel. Block = TC_WARPS wavefronts. Grid = (W/64, H/64, D).
__global__ void stencil_tc_kernel(const fp16 *__restrict__ in,
                                  float *__restrict__ out,
                                  const fp16 *__restrict__ bmat,
                                  const int *__restrict__ active, int D, int H,
                                  int W, int r, int rz) {
  __shared__ __align__(256) fp16 tile[TILE_ROWS_MAX * TILE_COLS];

  const int x0 = blockIdx.x * TC_BLOCK;
  const int y0 = blockIdx.y * TC_BLOCK;
  const int z = blockIdx.z;
  const int ny = 2 * r + 1;
  const int rows = TC_BLOCK + 2 * r;
  // Wavefront w owns the 32x32 sub-tile at (wy, wx) inside the block tile.
  const int warp = threadIdx.x / warpSize;
  const int wy = warp / 2;
  const int wx = warp % 2;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      wmma::fill_fragment(acc[i][j], 0.0f);

  for (int dzi = 0; dzi < 2 * rz + 1; ++dzi) {
    const int zz = z + dzi - rz;

    // Stage the halo of plane zz (zero outside the domain).
    for (int idx = threadIdx.x; idx < rows * TILE_COLS; idx += blockDim.x) {
      const int sr = idx / TILE_COLS;
      const int sc = idx % TILE_COLS;
      const int gy = y0 - r + sr;
      const int gx = x0 - TC_TILE + sc;
      fp16 v = static_cast<fp16>(0.0f);
      if (zz >= 0 && zz < D && gy >= 0 && gy < H && gx >= 0 && gx < W)
        v = in[((size_t)zz * H + gy) * W + gx];
      tile[idx] = v;
    }
    __syncthreads();

    for (int dyi = 0; dyi < ny; ++dyi) {
      for (int bi = 0; bi < 3; ++bi) {
        const int t = (dzi * ny + dyi) * 3 + bi;
        if (!active[t])
          continue;

        wmma::fragment<wmma::matrix_b, 16, 16, 16, fp16, wmma::row_major> fb;
        wmma::load_matrix_sync(fb, bmat + (size_t)t * TC_TILE * TC_TILE, TC_TILE);

#pragma unroll
        for (int wr = 0; wr < 2; ++wr) {
#pragma unroll
          for (int wc = 0; wc < 2; ++wc) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, fp16, wmma::row_major> fa;
            // Row offset: input row (y + dy) of the fragment's first output row.
            // Column offset: aligned 16-wide window (b) relative to the halo origin.
            const fp16 *src = tile +
                              (wy * 2 * TC_TILE + wr * TC_TILE + dyi) * TILE_COLS +
                              (wx * 2 + wc) * TC_TILE + TC_TILE * bi;
            wmma::load_matrix_sync(fa, src, TILE_COLS);
            wmma::mma_sync(acc[wr][wc], fa, fb, acc[wr][wc]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int wr = 0; wr < 2; ++wr)
#pragma unroll
    for (int wc = 0; wc < 2; ++wc)
      wmma::store_matrix_sync(
          out + ((size_t)z * H + y0 + wy * 2 * TC_TILE + wr * TC_TILE) * W +
              x0 + wx * 2 * TC_TILE + wc * TC_TILE,
          acc[wr][wc], W, wmma::mem_row_major);
}

// Baseline kernel. Block = 32x8 threads; each thread produces 4 outputs
// of the 32x32 tile (rows ty, ty+8, ty+16, ty+24). Halo tile and weights are
// staged in shared memory, and zero taps are skipped.
constexpr int BASE_TILE = 32;
constexpr int BASE_TX = 32;
constexpr int BASE_TY = 8;
constexpr int BASE_ROWS = BASE_TILE / BASE_TY;
constexpr int MAX_DENSE_TAPS =
    (2 * MAX_R + 1) * (2 * MAX_R + 1) * (2 * MAX_R + 1); // 3D: (2rz+1)(2r+1)^2

__global__ void stencil_base_kernel(const fp16 *__restrict__ in,
                                    float *__restrict__ out,
                                    const float *__restrict__ wts, int D,
                                    int H, int W, int r, int rz) {
  constexpr int MAX_T = BASE_TILE + 2 * MAX_R;
  __shared__ float tile[MAX_T * MAX_T];
  __shared__ float sw[MAX_DENSE_TAPS];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * BASE_TX + tx;
  const int nthreads = BASE_TX * BASE_TY;
  const int x0 = blockIdx.x * BASE_TILE;
  const int y0 = blockIdx.y * BASE_TILE;
  const int z = blockIdx.z;
  const int ny = 2 * r + 1;
  const int T = BASE_TILE + 2 * r;
  const int nw = (2 * rz + 1) * ny * ny;

  for (int i = tid; i < nw; i += nthreads)
    sw[i] = wts[i];

  float acc[BASE_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int dzi = 0; dzi < 2 * rz + 1; ++dzi) {
    const int zz = z + dzi - rz;
    __syncthreads(); // previous plane's reads are done; weights are visible

    for (int idx = tid; idx < T * T; idx += nthreads) {
      const int sr = idx / T;
      const int sc = idx % T;
      const int gy = y0 - r + sr;
      const int gx = x0 - r + sc;
      float v = 0.0f;
      if (zz >= 0 && zz < D && gy >= 0 && gy < H && gx >= 0 && gx < W)
        v = static_cast<float>(in[((size_t)zz * H + gy) * W + gx]);
      tile[idx] = v;
    }
    __syncthreads();

    for (int dyi = 0; dyi < ny; ++dyi)
      for (int dxi = 0; dxi < ny; ++dxi) {
        const float w = sw[(dzi * ny + dyi) * ny + dxi];
        if (w == 0.0f)
          continue;
#pragma unroll
        for (int q = 0; q < BASE_ROWS; ++q)
          acc[q] += w * tile[(ty + q * BASE_TY + dyi) * T + tx + dxi];
      }
  }

#pragma unroll
  for (int q = 0; q < BASE_ROWS; ++q)
    out[((size_t)z * H + y0 + ty + q * BASE_TY) * W + x0 + tx] = acc[q];
}

#ifdef USE_MIOPEN
#define CHECK_MIOPEN(call)                                                     \
  do {                                                                         \
    miopenStatus_t status_ = (call);                                           \
    if (status_ != miopenStatusSuccess) {                                      \
      fprintf(stderr, "MIOpen error: '%s'(%d) at %s:%d\n",                     \
              miopenGetErrorString(status_), status_, __FILE__, __LINE__);     \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// The stencil expressed as a convolution: N = C = K = 1, cross-correlation,
// "same" zero padding (pad = r in every spatial dim), stride/dilation 1. The
// filter is the dense (2rz+1) x (2r+1) x (2r+1) weight cube, so a star stencil
// still pays for all taps. The output is fp16 (fp32 accumulation, a single
// rounding at the end).
class MiopenStencil {
public:
  MiopenStencil(int dims, int D, int H, int W, int r, int rz) {
    CHECK_MIOPEN(miopenCreate(&handle_));
    CHECK_MIOPEN(miopenCreateTensorDescriptor(&xd_));
    CHECK_MIOPEN(miopenCreateTensorDescriptor(&yd_));
    CHECK_MIOPEN(miopenCreateTensorDescriptor(&wd_));
    CHECK_MIOPEN(miopenCreateConvolutionDescriptor(&cd_));

    const int nd = dims + 2;
    int tdim[5] = {1, 1, D, H, W};
    int fdim[5] = {1, 1, 2 * rz + 1, 2 * r + 1, 2 * r + 1};
    int pad[3] = {rz, r, r};
    int one[3] = {1, 1, 1};
    // 2D problems drop the depth dimension.
    const int skip = (dims == 2) ? 1 : 0;
    int td[5], fd[5], ts[5], fs[5];
    for (int i = 0, j = 0; i < 5; ++i) {
      if (i == 2 && skip)
        continue;
      td[j] = tdim[i];
      fd[j] = fdim[i];
      ++j;
    }
    ts[nd - 1] = fs[nd - 1] = 1;
    for (int i = nd - 2; i >= 0; --i) {
      ts[i] = ts[i + 1] * td[i + 1];
      fs[i] = fs[i + 1] * fd[i + 1];
    }

    CHECK_MIOPEN(miopenSetTensorDescriptor(xd_, miopenHalf, nd, td, ts));
    CHECK_MIOPEN(miopenSetTensorDescriptor(yd_, miopenHalf, nd, td, ts));
    CHECK_MIOPEN(miopenSetTensorDescriptor(wd_, miopenHalf, nd, fd, fs));
    CHECK_MIOPEN(miopenInitConvolutionNdDescriptor(cd_, dims, pad + skip, one,
                                                   one, miopenConvolution));
  }

  // Benchmark the available algorithms once (outside the timed region) and
  // keep the fastest one that works.
  void tune(const fp16 *x, const fp16 *w, fp16 *y) {
    CHECK_MIOPEN(miopenConvolutionForwardGetWorkSpaceSize(
        handle_, wd_, xd_, cd_, yd_, &ws_bytes_));
    if (ws_bytes_)
      CHECK_HIP_ERROR(hipMalloc(&ws_, ws_bytes_));
    miopenConvAlgoPerf_t perf[8];
    int found = 0;
    CHECK_MIOPEN(miopenFindConvolutionForwardAlgorithm(
        handle_, xd_, x, wd_, w, cd_, yd_, y, 8, &found, perf, ws_, ws_bytes_,
        false));
    if (found < 1) {
      fprintf(stderr, "MIOpen: no usable forward convolution algorithm\n");
      exit(EXIT_FAILURE);
    }
    algo_ = perf[0].fwd_algo;
  }

  void run(const fp16 *x, const fp16 *w, fp16 *y) {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_MIOPEN(miopenConvolutionForward(handle_, &alpha, xd_, x, wd_, w, cd_,
                                          algo_, &beta, yd_, y, ws_,
                                          ws_bytes_));
  }

  ~MiopenStencil() {
    if (ws_)
      (void)hipFree(ws_);
    miopenDestroyConvolutionDescriptor(cd_);
    miopenDestroyTensorDescriptor(wd_);
    miopenDestroyTensorDescriptor(yd_);
    miopenDestroyTensorDescriptor(xd_);
    miopenDestroy(handle_);
  }

private:
  miopenHandle_t handle_ = nullptr;
  miopenTensorDescriptor_t xd_ = nullptr, yd_ = nullptr, wd_ = nullptr;
  miopenConvolutionDescriptor_t cd_ = nullptr;
  miopenConvFwdAlgorithm_t algo_ = miopenConvolutionFwdAlgoGEMM;
  void *ws_ = nullptr;
  size_t ws_bytes_ = 0;
};
#endif

template <typename F>
double time_ms_per_iter(F launch, int repeat) {
  for (int i = 0; i < 100; ++i) // warmup
    launch();
  CHECK_HIP_ERROR(hipDeviceSynchronize());
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    launch();
  CHECK_HIP_ERROR(hipDeviceSynchronize());
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count() / repeat;
}

int main(int argc, char *argv[]) {
  if (argc != 7) {
    printf("Usage: %s <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> "
           "<repeat> <verify 0|1>\n",
           argv[0]);
    return 1;
  }
  const int shape = atoi(argv[1]);
  const int r = atoi(argv[2]);
  const int dims = atoi(argv[3]);
  const int N = atoi(argv[4]);
  const int repeat = atoi(argv[5]);
  const bool verify = atoi(argv[6]) != 0;

  if (shape != SHAPE_BOX && shape != SHAPE_STAR) {
    printf("shape must be 0 (box) or 1 (star)\n");
    return 1;
  }
  if (r != 1 && r != 3 && r != 7) {
    printf("radius must be 1, 3 or 7\n");
    return 1;
  }
  if (dims != 2 && dims != 3) {
    printf("dims must be 2 or 3\n");
    return 1;
  }
  if (repeat <= 0) {
    printf("repeat must be positive\n");
    return 1;
  }
  if (N <= 0 || N % TC_BLOCK != 0) {
    printf("size must be a positive multiple of %d\n", TC_BLOCK);
    return 1;
  }

  int device = 0;
  CHECK_HIP_ERROR(hipGetDevice(&device));
  int wave_size = 0;
  CHECK_HIP_ERROR(hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, device));
  if (wave_size != 64) {
    printf("this kernel expects wavefront size 64 (found %d)\n", wave_size);
    return 1;
  }

  const int H = N;
  const int W = N;
  const int D = (dims == 3) ? N : 1;
  const int rz = (dims == 3) ? r : 0;
  const size_t npts = (size_t)D * H * W;

  std::vector<fp16> hin(npts);
  for (int z = 0; z < D; ++z)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        hin[((size_t)z * H + y) * W + x] = static_cast<fp16>(input_value(z, y, x));

  std::vector<fp16> hbmat;
  std::vector<int> hactive;
  build_band_matrices<fp16>(shape, r, rz, hbmat, hactive);
  const std::vector<float> hw = dense_weights(shape, r, rz);

  fp16 *din = nullptr;
  float *dout_tc = nullptr;
  float *dout_base = nullptr;
  fp16 *dbmat = nullptr;
  int *dactive = nullptr;
  float *dw = nullptr;
  CHECK_HIP_ERROR(hipMalloc((void **)&din, npts * sizeof(fp16)));
  CHECK_HIP_ERROR(hipMalloc((void **)&dout_tc, npts * sizeof(float)));
  CHECK_HIP_ERROR(hipMalloc((void **)&dout_base, npts * sizeof(float)));
  CHECK_HIP_ERROR(hipMalloc((void **)&dbmat, hbmat.size() * sizeof(fp16)));
  CHECK_HIP_ERROR(hipMalloc((void **)&dactive, hactive.size() * sizeof(int)));
  CHECK_HIP_ERROR(hipMalloc((void **)&dw, hw.size() * sizeof(float)));

#ifdef USE_MIOPEN
  std::vector<fp16> hw16(hw.size());
  for (size_t i = 0; i < hw.size(); ++i)
    hw16[i] = static_cast<fp16>(hw[i]);
  fp16 *dw16 = nullptr;
  fp16 *dout_dnn = nullptr;
  CHECK_HIP_ERROR(hipMalloc((void **)&dw16, hw16.size() * sizeof(fp16)));
  CHECK_HIP_ERROR(hipMalloc((void **)&dout_dnn, npts * sizeof(fp16)));
  CHECK_HIP_ERROR(hipMemcpy(dw16, hw16.data(), hw16.size() * sizeof(fp16), hipMemcpyHostToDevice));
#endif

  CHECK_HIP_ERROR(hipMemcpy(din, hin.data(), npts * sizeof(fp16), hipMemcpyHostToDevice));
  CHECK_HIP_ERROR(hipMemcpy(dbmat, hbmat.data(), hbmat.size() * sizeof(fp16), hipMemcpyHostToDevice));
  CHECK_HIP_ERROR(hipMemcpy(dactive, hactive.data(), hactive.size() * sizeof(int), hipMemcpyHostToDevice));
  CHECK_HIP_ERROR(hipMemcpy(dw, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice));

  const dim3 tc_grid(W / TC_BLOCK, H / TC_BLOCK, D);
  const dim3 tc_block(wave_size * TC_WARPS);
  const dim3 base_grid(W / BASE_TILE, H / BASE_TILE, D);
  const dim3 base_block(BASE_TX, BASE_TY);

  auto run_tc = [&]() {
    stencil_tc_kernel<<<tc_grid, tc_block>>>(din, dout_tc, dbmat, dactive, D, H, W, r, rz);
  };
  auto run_base = [&]() {
    stencil_base_kernel<<<base_grid, base_block>>>(din, dout_base, dw, D, H, W, r, rz);
  };

  const double t_tc_ms = time_ms_per_iter(run_tc, repeat);
  const double t_base_ms = time_ms_per_iter(run_base, repeat);
  CHECK_HIP_ERROR(hipGetLastError());
#ifdef USE_MIOPEN
  MiopenStencil dnn(dims, D, H, W, r, rz);
  dnn.tune(din, dw16, dout_dnn);
  auto run_dnn = [&]() { dnn.run(din, dw16, dout_dnn); };
  const double t_dnn_ms = time_ms_per_iter(run_dnn, repeat);
  CHECK_HIP_ERROR(hipGetLastError());
#endif

  const double points = static_cast<double>(npts);
  std::cout << "shape, radius, dims, size, nonzero taps: "
            << (shape == SHAPE_BOX ? "box" : "star") << ", " << r << ", " << dims
            << ", " << N << ", " << count_nonzero_taps(hw) << std::endl;
  std::cout << "tensor-core  time(ms/iter): " << t_tc_ms
            << "  GStencil/s: " << points / t_tc_ms * 1e-6 << std::endl;
  std::cout << "baseline     time(ms/iter): " << t_base_ms
            << "  GStencil/s: " << points / t_base_ms * 1e-6 << std::endl;
  std::cout << "speedup (baseline time / tensor-core time): "
            << t_base_ms / t_tc_ms << "x" << std::endl;
#ifdef USE_MIOPEN
  std::cout << "MIOpen       time(ms/iter): " << t_dnn_ms
            << "  GStencil/s: " << points / t_dnn_ms * 1e-6 << std::endl;
  std::cout << "speedup (MIOpen time / tensor-core time): "
            << t_dnn_ms / t_tc_ms << "x" << std::endl;
#endif

  bool verified = true;
  if (verify) {
    std::vector<float> ref;
    stencil_reference(shape, r, rz, D, H, W, ref);
    std::vector<float> htc(npts);
    std::vector<float> hbase(npts);
    CHECK_HIP_ERROR(hipMemcpy(htc.data(), dout_tc, npts * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(hbase.data(), dout_base, npts * sizeof(float), hipMemcpyDeviceToHost));
    std::cout << "Tensor-core result:" << std::endl;
    const bool ok_tc = compare_exact(htc.data(), ref);
    std::cout << "Baseline result:" << std::endl;
    const bool ok_base = compare_exact(hbase.data(), ref);
    bool ok_dnn = true;
#ifdef USE_MIOPEN
    // MIOpen writes fp16; the reference values are integers accumulated exactly
    // in fp32, so the expected output is the reference rounded once to fp16.
    std::vector<fp16> hdnn16(npts);
    CHECK_HIP_ERROR(hipMemcpy(hdnn16.data(), dout_dnn, npts * sizeof(fp16), hipMemcpyDeviceToHost));
    std::vector<float> hdnn(npts);
    std::vector<float> ref16(npts);
    for (size_t i = 0; i < npts; ++i) {
      hdnn[i] = static_cast<float>(hdnn16[i]);
      ref16[i] = static_cast<float>(static_cast<fp16>(ref[i]));
    }
    std::cout << "MIOpen result:" << std::endl;
    ok_dnn = compare_exact(hdnn.data(), ref16);
#endif
    verified = ok_tc && ok_base && ok_dnn;
    std::cout << (verified ? "PASSED" : "FAILED") << std::endl;
  } else {
    std::cout << "Skip validating result with reference" << std::endl;
  }

  CHECK_HIP_ERROR(hipFree(din));
  CHECK_HIP_ERROR(hipFree(dout_tc));
  CHECK_HIP_ERROR(hipFree(dout_base));
  CHECK_HIP_ERROR(hipFree(dbmat));
  CHECK_HIP_ERROR(hipFree(dactive));
  CHECK_HIP_ERROR(hipFree(dw));
#ifdef USE_MIOPEN
  CHECK_HIP_ERROR(hipFree(dw16));
  CHECK_HIP_ERROR(hipFree(dout_dnn));
#endif
  return verified ? 0 : 1;
}
