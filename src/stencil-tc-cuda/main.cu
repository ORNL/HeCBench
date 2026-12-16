// Stencil computation on Tensor Cores
//
// Each block computes a 64x64 output tile of one plane with 4 warps; each warp
// owns a 32x32 sub-tile (2x2 fragments of 16x16). A 2D/3D stencil of radius r
// is decomposed into banded 16x16 matrices (one per plane offset dz, row offset
// dy and 16-column window), so every term becomes an fp16 MMA (16x16x16) with
// fp32 accumulation. Baseline: a shared-memory tiled kernel that uses
// the same arithmetic. Optionally (-DUSE_CUDNN, make CUDNN=yes) the stencil is
// also run as a single-channel cuDNN convolution (cross-correlation with the
// dense weight cube, fp16 in/out, fp32 compute) for comparison.
//
// Usage: ./main <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> <repeat> <verify 0|1>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <iostream>
#include <mma.h>
#include <vector>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif

typedef half fp16;
using namespace nvcuda;

#include "reference.h"

#define CHECK_CUDA_ERROR(call)                                                 \
  do {                                                                         \
    cudaError_t status_ = (call);                                              \
    if (status_ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error: '%s'(%d) at %s:%d\n",                       \
              cudaGetErrorString(status_), status_, __FILE__, __LINE__);       \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// Tensor-core block tile: 64x64 outputs, computed by 4 warps (2x2), each warp
// owning a 32x32 sub-tile (2x2 fragments of 16x16). Shared-memory halo tile:
// (64 + 2r) rows x 96 columns = 16 halo + 64 outputs + 16 halo, a multiple of 16
// so every fragment pointer stays 32-byte aligned.
constexpr int TC_WARPS = 4;
constexpr int TILE_ROWS_MAX = TC_BLOCK + 2 * MAX_R;
constexpr int TILE_COLS = TC_BLOCK + 2 * TC_TILE;

// Tensor-core kernel. Block = TC_WARPS warps. Grid = (W/64, H/64, D).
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
  // Warp w owns the 32x32 sub-tile at (wy, wx) inside the block tile.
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

// Baseline kernel. Block = 32x8 threads; each thread produces 4 outputs of the
// 32x32 tile (rows ty, ty+8, ty+16, ty+24). Halo tile and weights are staged in
// shared memory, and zero taps are skipped.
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

#ifdef USE_CUDNN
#define CHECK_CUDNN(call)                                                      \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "cuDNN error: '%s'(%d) at %s:%d\n",                      \
              cudnnGetErrorString(status_), status_, __FILE__, __LINE__);      \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// The stencil expressed as a convolution: N = C = K = 1, cross-correlation,
// "same" zero padding (pad = r in every spatial dim), stride/dilation 1. The
// filter is the dense (2rz+1) x (2r+1) x (2r+1) weight cube, so a star stencil
// still pays for all taps. cuDNN has no fp16-in / fp32-out convolution, so the
// output is fp16 (fp32 accumulation, a single rounding at the end).
class CudnnStencil {
public:
  CudnnStencil(int dims, int D, int H, int W, int r, int rz) {
    CHECK_CUDNN(cudnnCreate(&handle_));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&xd_));
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&yd_));
    CHECK_CUDNN(cudnnCreateFilterDescriptor(&wd_));
    CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&cd_));

    const int nd = dims + 2;
    int tdim[5] = {1, 1, D, H, W};
    int fdim[5] = {1, 1, 2 * rz + 1, 2 * r + 1, 2 * r + 1};
    int pad[3] = {rz, r, r};
    int one[3] = {1, 1, 1};
    // 2D problems drop the depth dimension.
    const int skip = (dims == 2) ? 1 : 0;
    int td[5], fd[5], ts[5];
    for (int i = 0, j = 0; i < 5; ++i) {
      if (i == 2 && skip)
        continue;
      td[j] = tdim[i];
      fd[j] = fdim[i];
      ++j;
    }
    ts[nd - 1] = 1;
    for (int i = nd - 2; i >= 0; --i)
      ts[i] = ts[i + 1] * td[i + 1];

    CHECK_CUDNN(cudnnSetTensorNdDescriptor(xd_, CUDNN_DATA_HALF, nd, td, ts));
    CHECK_CUDNN(cudnnSetTensorNdDescriptor(yd_, CUDNN_DATA_HALF, nd, td, ts));
    CHECK_CUDNN(cudnnSetFilterNdDescriptor(wd_, CUDNN_DATA_HALF,
                                           CUDNN_TENSOR_NCHW, nd, fd));
    CHECK_CUDNN(cudnnSetConvolutionNdDescriptor(
        cd_, dims, pad + skip, one, one, CUDNN_CROSS_CORRELATION,
        CUDNN_DATA_FLOAT));
    CHECK_CUDNN(cudnnSetConvolutionMathType(cd_, CUDNN_TENSOR_OP_MATH));
  }

  // Benchmark the available algorithms once (outside the timed region) and
  // keep the fastest one that works.
  void tune() {
    int n = 0;
    CHECK_CUDNN(cudnnGetConvolutionForwardAlgorithmMaxCount(handle_, &n));
    std::vector<cudnnConvolutionFwdAlgoPerf_t> perf(n);
    int found = 0;
    CHECK_CUDNN(cudnnFindConvolutionForwardAlgorithm(
        handle_, xd_, wd_, cd_, yd_, n, &found, perf.data()));
    bool ok = false;
    for (int i = 0; i < found && !ok; ++i) {
      if (perf[i].status != CUDNN_STATUS_SUCCESS)
        continue;
      // The finder may benchmark a different math mode than the descriptor's
      // initial preference. Replay the selected algorithm with that same mode.
      CHECK_CUDNN(cudnnSetConvolutionMathType(cd_, perf[i].mathType));
      if (cudnnGetConvolutionForwardWorkspaceSize(
              handle_, xd_, wd_, cd_, yd_, perf[i].algo, &ws_bytes_) !=
          CUDNN_STATUS_SUCCESS)
        continue;
      algo_ = perf[i].algo;
      ok = true;
    }
    if (!ok) {
      fprintf(stderr, "cuDNN: no usable forward convolution algorithm\n");
      exit(EXIT_FAILURE);
    }
    if (ws_bytes_)
      CHECK_CUDA_ERROR(cudaMalloc(&ws_, ws_bytes_));
  }

  void run(const fp16 *x, const fp16 *w, fp16 *y) {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnConvolutionForward(handle_, &alpha, xd_, x, wd_, w, cd_,
                                        algo_, ws_, ws_bytes_, &beta, yd_, y));
  }

  ~CudnnStencil() {
    if (ws_)
      cudaFree(ws_);
    cudnnDestroyConvolutionDescriptor(cd_);
    cudnnDestroyFilterDescriptor(wd_);
    cudnnDestroyTensorDescriptor(yd_);
    cudnnDestroyTensorDescriptor(xd_);
    cudnnDestroy(handle_);
  }

private:
  cudnnHandle_t handle_ = nullptr;
  cudnnTensorDescriptor_t xd_ = nullptr, yd_ = nullptr;
  cudnnFilterDescriptor_t wd_ = nullptr;
  cudnnConvolutionDescriptor_t cd_ = nullptr;
  cudnnConvolutionFwdAlgo_t algo_ = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  void *ws_ = nullptr;
  size_t ws_bytes_ = 0;
};
#endif

template <typename F>
double time_ms_per_iter(F launch, int repeat) {
  for (int i = 0; i < 100; ++i) // warmup
    launch();
  CHECK_CUDA_ERROR(cudaDeviceSynchronize());
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    launch();
  CHECK_CUDA_ERROR(cudaDeviceSynchronize());
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count() / repeat;
}

int main(int argc, char *argv[]) {
  StencilArgs args{};
#ifdef USE_CUDNN
  constexpr auto stride_library = "cuDNN";
#else
  constexpr const char *stride_library = nullptr;
#endif
  if (!parse_stencil_args(argc, argv, args, stride_library))
    return 1;
  const int shape = args.shape, r = args.r, rz = args.rz;
  const int dims = args.dims;
  const int N = args.N, D = args.D, repeat = args.repeat;
  const bool verify = args.verify;
  const size_t npts = args.npts;
  const int H = N;
  const int W = N;

  // The baseline uses the smaller tile and therefore the larger grid.
  constexpr int max_grid_yz = 65535;
  if (H / BASE_TILE > max_grid_yz || D > max_grid_yz) {
    std::fprintf(stderr, "size exceeds the CUDA launch grid limits\n");
    return 1;
  }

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
  CHECK_CUDA_ERROR(cudaMalloc((void **)&din, npts * sizeof(fp16)));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dout_tc, npts * sizeof(float)));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dout_base, npts * sizeof(float)));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dbmat, hbmat.size() * sizeof(fp16)));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dactive, hactive.size() * sizeof(int)));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dw, hw.size() * sizeof(float)));

#ifdef USE_CUDNN
  std::vector<fp16> hw16(hw.size());
  for (size_t i = 0; i < hw.size(); ++i)
    hw16[i] = static_cast<fp16>(hw[i]);
  fp16 *dw16 = nullptr;
  fp16 *dout_dnn = nullptr;
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dw16, hw16.size() * sizeof(fp16)));
  CHECK_CUDA_ERROR(cudaMalloc((void **)&dout_dnn, npts * sizeof(fp16)));
  CHECK_CUDA_ERROR(cudaMemcpy(dw16, hw16.data(), hw16.size() * sizeof(fp16), cudaMemcpyHostToDevice));
#endif

  CHECK_CUDA_ERROR(cudaMemcpy(din, hin.data(), npts * sizeof(fp16), cudaMemcpyHostToDevice));
  CHECK_CUDA_ERROR(cudaMemcpy(dbmat, hbmat.data(), hbmat.size() * sizeof(fp16), cudaMemcpyHostToDevice));
  CHECK_CUDA_ERROR(cudaMemcpy(dactive, hactive.data(), hactive.size() * sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA_ERROR(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));

  const dim3 tc_grid(W / TC_BLOCK, H / TC_BLOCK, D);
  const dim3 tc_block(32 * TC_WARPS);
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
  CHECK_CUDA_ERROR(cudaGetLastError());
#ifdef USE_CUDNN
  CudnnStencil dnn(dims, D, H, W, r, rz);
  dnn.tune();
  auto run_dnn = [&]() { dnn.run(din, dw16, dout_dnn); };
  const double t_dnn_ms = time_ms_per_iter(run_dnn, repeat);
  CHECK_CUDA_ERROR(cudaGetLastError());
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
#ifdef USE_CUDNN
  std::cout << "cuDNN        time(ms/iter): " << t_dnn_ms
            << "  GStencil/s: " << points / t_dnn_ms * 1e-6 << std::endl;
  std::cout << "speedup (cuDNN time / tensor-core time): "
            << t_dnn_ms / t_tc_ms << "x" << std::endl;
#endif

  bool verified = true;
  if (verify) {
    std::vector<float> ref;
    stencil_reference(shape, r, rz, D, H, W, ref);
    std::vector<float> htc(npts);
    std::vector<float> hbase(npts);
    CHECK_CUDA_ERROR(cudaMemcpy(htc.data(), dout_tc, npts * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaMemcpy(hbase.data(), dout_base, npts * sizeof(float), cudaMemcpyDeviceToHost));
    std::cout << "Tensor-core result:" << std::endl;
    const bool ok_tc = compare_exact(htc.data(), ref);
    std::cout << "Baseline result:" << std::endl;
    const bool ok_base = compare_exact(hbase.data(), ref);
    bool ok_dnn = true;
#ifdef USE_CUDNN
    // cuDNN writes fp16; the reference values are integers accumulated exactly
    // in fp32, so the expected output is the reference rounded once to fp16.
    std::vector<fp16> hdnn16(npts);
    CHECK_CUDA_ERROR(cudaMemcpy(hdnn16.data(), dout_dnn, npts * sizeof(fp16), cudaMemcpyDeviceToHost));
    std::vector<float> hdnn(npts);
    std::vector<float> ref16(npts);
    for (size_t i = 0; i < npts; ++i) {
      hdnn[i] = static_cast<float>(hdnn16[i]);
      ref16[i] = static_cast<float>(static_cast<fp16>(ref[i]));
    }
    std::cout << "cuDNN result:" << std::endl;
    ok_dnn = compare_exact(hdnn.data(), ref16);
#endif
    verified = ok_tc && ok_base && ok_dnn;
    std::cout << (verified ? "PASSED" : "FAILED") << std::endl;
  } else {
    std::cout << "Skip validating result with reference" << std::endl;
  }

  CHECK_CUDA_ERROR(cudaFree(din));
  CHECK_CUDA_ERROR(cudaFree(dout_tc));
  CHECK_CUDA_ERROR(cudaFree(dout_base));
  CHECK_CUDA_ERROR(cudaFree(dbmat));
  CHECK_CUDA_ERROR(cudaFree(dactive));
  CHECK_CUDA_ERROR(cudaFree(dw));
#ifdef USE_CUDNN
  CHECK_CUDA_ERROR(cudaFree(dw16));
  CHECK_CUDA_ERROR(cudaFree(dout_dnn));
#endif
  return verified ? 0 : 1;
}
