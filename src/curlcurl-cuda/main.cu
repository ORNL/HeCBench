// Cylindrical fast subdomain solver from TokaGLINT
// (https://doi.org/10.5281/zenodo.20374917)
//
// A group of equal-radius subdomains shares one operator. Each subdomain solve is
//   1. forward transform: radial transpose, then batched GEMMs along theta and z with the
//      SVD factors of the 1D forward-difference matrix
//   2. interleave (E, F, G) into a mode-major layout
//   3. one dense (3 nr) x (3 nr) pre-inverted block per (theta, z) mode, applied with a
//      strided batched GEMM across all subdomains of the group
//   4. inverse transform, reading the mode-major block-solve output directly

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "reference.h"

#define CHECK_CUDA(call)                                                          \
  do {                                                                            \
    cudaError_t err = (call);                                                     \
    if (err != cudaSuccess) {                                                     \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, \
              __LINE__);                                                          \
      exit(1);                                                                    \
    }                                                                             \
  } while (0)

#define CHECK_CUBLAS(call)                                                        \
  do {                                                                            \
    cublasStatus_t st = (call);                                                   \
    if (st != CUBLAS_STATUS_SUCCESS) {                                            \
      fprintf(stderr, "cuBLAS error %d at %s:%d\n", st, __FILE__, __LINE__);      \
      exit(1);                                                                    \
    }                                                                             \
  } while (0)

// Transposes go through TILE x TILE tiles in shared memory so that loads and stores coalesce
#define TILE 32
#define TILE_ROWS 8

// Launches are capped at this many blocks per grid dimension; the kernels loop over the rest
static const int64_t max_grid = 65535;

// C_b = A_b^T for every matrix in the batch. A_b is x_m x x_n with column stride lda and row
// stride in_stride; C_b has leading dimension x_n. Subdomain edges are at most 32, so in-matrix
// indices fit in int, except col * lda, which spans all subdomains when reading the block-solve
// output.
__global__ void batched_transpose_ptrs_kernel(const double *const *__restrict__ input_ptrs,
                                              double *const *__restrict__ output_ptrs,
                                              const int x_m, const int x_n, const int64_t lda,
                                              const int in_stride, const int64_t batch_count)
{
  __shared__ double tile[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int c0 = blockIdx.y * TILE;
  const int r0 = blockIdx.z * TILE;
  for (int64_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
    const double *in = input_ptrs[b];
    double *out = output_ptrs[b];
    for (int j = ty; j < TILE; j += TILE_ROWS) {
      const int row = r0 + tx, col = c0 + j;
      if (row < x_m && col < x_n) tile[j][tx] = in[col * lda + row * in_stride];
    }
    __syncthreads();
    for (int j = ty; j < TILE; j += TILE_ROWS) {
      const int row = r0 + j, col = c0 + tx;
      if (row < x_m && col < x_n) out[row * x_n + col] = tile[tx][j];
    }
    __syncthreads();
  }
}

// [comp][sub][pn] -> [mode][sub][3 nr], so that each mode's block-solve operand is one
// contiguous (3 nr) x count matrix. One thread per point of a subdomain, looping over subdomains.
__global__ void interleave_batch_kernel(const double *__restrict__ d_E1p,
                                        const double *__restrict__ d_F1p,
                                        const double *__restrict__ d_G1p,
                                        double *__restrict__ d_r, const int nr, const int pn,
                                        const int64_t count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pn) return;
  const int r = i % nr, mode = i / nr;
  const int64_t bd = 3 * nr;
  for (int64_t s = blockIdx.y; s < count; s += gridDim.y) {
    const int64_t src = s * pn + i;
    double *dst = d_r + (mode * count + s) * bd + 3 * r;
    dst[0] = d_E1p[src];
    dst[1] = d_F1p[src];
    dst[2] = d_G1p[src];
  }
}

static void batched_transpose(const double *const *in, double *const *out, int64_t x_m,
                              int64_t x_n, int64_t lda, int64_t in_stride, int64_t batch_count)
{
  const dim3 grid(std::min(batch_count, max_grid), (x_n + TILE - 1) / TILE,
                  (x_m + TILE - 1) / TILE);
  batched_transpose_ptrs_kernel<<<grid, dim3(TILE, TILE_ROWS)>>>(in, out, x_m, x_n, lda,
                                                                 in_stride, batch_count);
}

struct Solver {
  int64_t nr, nt, nz, count, pn;
  cublasHandle_t handle;
  // field buffers, component-major [comp][sub][pn]
  double *d_in, *d_t, *d_p, *d_e1, *d_out, *d_blocks;
  // mode-major buffers [mode][sub][3 nr] around the block solve
  double *d_r, *d_c;
  // per (sub, comp) pointer arrays, index 3 * sub + comp; p_c points into the mode-major d_c
  double **p_in, **p_t, **p_p, **p_e1, **p_c, **p_out;
  double **p_theta_fwd, **p_z_fwd, **p_theta_inv, **p_z_inv;
};

static void forward_transform(Solver &S, double *const *in, double **out)
{
  const double one = 1.0, zero = 0.0;
  const int64_t nb = 3 * S.count;

  // r: layout (r, theta, z) -> (theta, z, r)
  batched_transpose(in, S.p_t, S.nr, S.nt * S.nz, S.nr, 1, nb);
  // theta: (theta, z, r) -> (z, r, theta)
  CHECK_CUBLAS(cublasDgemmBatched_64(S.handle, CUBLAS_OP_T, CUBLAS_OP_T, S.nr * S.nz, S.nt, S.nt,
                                  &one, S.p_t, S.nt, S.p_theta_fwd, S.nt, &zero, S.p_p,
                                  S.nr * S.nz, nb));
  // z: (z, r, theta) -> (r, theta, z)
  CHECK_CUBLAS(cublasDgemmBatched_64(S.handle, CUBLAS_OP_T, CUBLAS_OP_T, S.nr * S.nt, S.nz, S.nz,
                                  &one, S.p_p, S.nz, S.p_z_fwd, S.nz, &zero, out, S.nr * S.nt,
                                  nb));
}

static void inverse_transform(Solver &S, double *const *in, double **out)
{
  const double one = 1.0, zero = 0.0;
  const int64_t nb = 3 * S.count;

  // the input is the mode-major block-solve output: rows (r) are 3 elements apart and
  // columns (modes) are count * 3 nr elements apart
  batched_transpose(in, S.p_t, S.nr, S.nt * S.nz, 3 * S.nr * S.count, 3, nb);
  CHECK_CUBLAS(cublasDgemmBatched_64(S.handle, CUBLAS_OP_T, CUBLAS_OP_T, S.nr * S.nz, S.nt, S.nt,
                                  &one, S.p_t, S.nt, S.p_theta_inv, S.nt, &zero, S.p_p,
                                  S.nr * S.nz, nb));
  CHECK_CUBLAS(cublasDgemmBatched_64(S.handle, CUBLAS_OP_T, CUBLAS_OP_T, S.nr * S.nt, S.nz, S.nz,
                                  &one, S.p_p, S.nz, S.p_z_inv, S.nz, &zero, out, S.nr * S.nt,
                                  nb));
}

static void block_solve(Solver &S)
{
  const double one = 1.0, zero = 0.0;
  const int64_t threads = 256;
  const int64_t cs = S.count * S.pn;
  const dim3 grid((S.pn + threads - 1) / threads, std::min(S.count, max_grid));
  const int64_t bd = 3 * S.nr;
  const int64_t modes = S.nt * S.nz;

  interleave_batch_kernel<<<grid, threads>>>(S.d_e1, S.d_e1 + cs, S.d_e1 + 2 * cs, S.d_r, S.nr,
                                             S.pn, S.count);
  // d_r / d_c are [mode][subdomain][3 nr]: one (3 nr) x count GEMM operand per mode
  CHECK_CUBLAS(cublasDgemmStridedBatched_64(S.handle, CUBLAS_OP_N, CUBLAS_OP_N, bd, S.count, bd,
                                            &one, S.d_blocks, bd, bd * bd, S.d_r, bd,
                                            bd * S.count, &zero, S.d_c, bd, bd * S.count,
                                            modes));
}

static void fast_solve(Solver &S)
{
  forward_transform(S, S.p_in, S.p_e1);
  block_solve(S);
  inverse_transform(S, S.p_c, S.p_out);
}

static double **make_ptrs(double *base, int64_t count, int64_t pn)
{
  std::vector<double *> h(3 * count);
  for (int64_t s = 0; s < count; s++)
    for (int64_t c = 0; c < 3; c++) h[3 * s + c] = base + (c * count + s) * pn;
  double **d;
  CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(double *)));
  CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(double *), cudaMemcpyHostToDevice));
  return d;
}

// pointer per (sub, comp) to the first element of that subdomain and component in a
// [mode][sub][3 nr] buffer
static double **make_mode_major_ptrs(double *base, int64_t count, int64_t nr)
{
  std::vector<double *> h(3 * count);
  for (int64_t s = 0; s < count; s++)
    for (int64_t c = 0; c < 3; c++) h[3 * s + c] = base + 3 * nr * s + c;
  double **d;
  CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(double *)));
  CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(double *), cudaMemcpyHostToDevice));
  return d;
}

// matrix pointer per (sub, comp): the component listed in `alt` uses matrix b, the others a
static double **make_matrix_ptrs(double *a, double *b, int64_t alt, int64_t count)
{
  std::vector<double *> h(3 * count);
  for (int64_t s = 0; s < count; s++)
    for (int64_t c = 0; c < 3; c++) h[3 * s + c] = (c == alt) ? b : a;
  double **d;
  CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(double *)));
  CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(double *), cudaMemcpyHostToDevice));
  return d;
}

static double *upload(const std::vector<double> &h)
{
  double *d;
  CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char *argv[])
{
  if (argc != 6) {
    printf("Usage: %s <nr> <ntheta> <nz> <number of subdomains> <repeat>\n", argv[0]);
    printf("  each subdomain edge must be in [2, 32]\n");
    return 1;
  }
  const int64_t nr = atoll(argv[1]);
  const int64_t nt = atoll(argv[2]);
  const int64_t nz = atoll(argv[3]);
  const int64_t count = atoll(argv[4]);
  const int64_t repeat = atoll(argv[5]);
  if (nr < 2 || nr > 32 || nt < 2 || nt > 32 || nz < 2 || nz > 32 || count < 1 || repeat < 1) {
    printf("Invalid arguments: edges must be in [2, 32], count and repeat must be positive\n");
    return 1;
  }

  const int64_t pn = nr * nt * nz;
  const int64_t bytes = sizeof(double);
  if (count > INT64_MAX / (3 * pn * bytes)) {
    printf("Invalid arguments: the field buffer size overflows a 64-bit integer\n");
    return 1;
  }

  // TokaGLINT defaults: dt = 8, unit spacing; r0 is the reference radius of the group
  const double dt = 8.0, dr = 1.0, dtheta = 1.0, dz = 1.0;
  const double r0 = 1920.0, r_start = 0.0;
  const double alpha = 0.25 * dt * dt;

  const int64_t cs = count * pn;
  const int64_t field = 3 * cs;
  const int64_t bd = 3 * nr;
  const int64_t modes = nt * nz;

  printf("Subdomain %" PRId64 " x %" PRId64 " x %" PRId64 ", %" PRId64 " subdomains, %" PRId64
         " modes, block size %" PRId64 "\n", nr, nt, nz, count, modes, bd);

  std::vector<double> g(nr);
  for (int64_t i = 0; i < nr; i++) g[i] = r0 / (r0 + r_start + i * dr);

  std::vector<double> Ut, Vt, st, Uz, Vz, sz;
  difference_svd(nt, Ut, Vt, st);
  difference_svd(nz, Uz, Vz, sz);
  std::vector<double> Ut_T, Vt_T, Uz_T, Vz_T;
  transpose_square(nt, Ut, Ut_T);
  transpose_square(nt, Vt, Vt_T);
  transpose_square(nz, Uz, Uz_T);
  transpose_square(nz, Vz, Vz_T);

  std::vector<double> blocks;
  auto ts = std::chrono::steady_clock::now();
  build_mode_blocks(nr, nt, nz, alpha, dr, dtheta, dz, g, st, sz, blocks);
  auto te = std::chrono::steady_clock::now();
  printf("Host block assembly and inversion: %.3f (s)\n",
         std::chrono::duration<double>(te - ts).count());

  std::vector<double> b(field), x(field);
  std::mt19937 gen(19937);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (auto &v : b) v = dist(gen);

  Solver S;
  S.nr = nr; S.nt = nt; S.nz = nz; S.count = count; S.pn = pn;
  CHECK_CUBLAS(cublasCreate(&S.handle));

  S.d_in = upload(b);
  CHECK_CUDA(cudaMalloc(&S.d_t, field * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&S.d_p, field * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&S.d_e1, field * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&S.d_out, field * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&S.d_r, field * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&S.d_c, field * sizeof(double)));
  S.d_blocks = upload(blocks);

  S.p_in = make_ptrs(S.d_in, count, pn);
  S.p_t = make_ptrs(S.d_t, count, pn);
  S.p_p = make_ptrs(S.d_p, count, pn);
  S.p_e1 = make_ptrs(S.d_e1, count, pn);
  S.p_c = make_mode_major_ptrs(S.d_c, count, nr);
  S.p_out = make_ptrs(S.d_out, count, pn);

  // theta: E, G use V_theta and F uses U_theta; z: E, F use V_z and G uses U_z
  double *d_Vt = upload(Vt), *d_Ut = upload(Ut), *d_Vt_T = upload(Vt_T), *d_Ut_T = upload(Ut_T);
  double *d_Vz = upload(Vz), *d_Uz = upload(Uz), *d_Vz_T = upload(Vz_T), *d_Uz_T = upload(Uz_T);
  S.p_theta_fwd = make_matrix_ptrs(d_Vt_T, d_Ut_T, 1, count);
  S.p_theta_inv = make_matrix_ptrs(d_Vt, d_Ut, 1, count);
  S.p_z_fwd = make_matrix_ptrs(d_Vz_T, d_Uz_T, 2, count);
  S.p_z_inv = make_matrix_ptrs(d_Vz, d_Uz, 2, count);

  // warmup and verification
  fast_solve(S);
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(x.data(), S.d_out, field * sizeof(double), cudaMemcpyDeviceToHost));
  const double res = max_relative_residual(nr, nt, nz, count, alpha, dr, dtheta, dz, g, b, x);
  printf("Max relative residual ||Ax - b|| / ||b||: %e\n", res);

  ts = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < repeat; i++) fast_solve(S);
  CHECK_CUDA(cudaDeviceSynchronize());
  te = std::chrono::steady_clock::now();
  const double avg_us = std::chrono::duration<double, std::micro>(te - ts).count() / repeat;

  const double flops = 2.0 * 2.0 * 3.0 * count * pn * (nt + nz) + 2.0 * bd * bd * count * modes;
  printf("Average execution time of the fast solve: %f (us)\n", avg_us);
  printf("Performance: %.2f GFLOP/s\n", flops / (avg_us * 1e3));

  cudaEvent_t e0, e1, e2, e3;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  CHECK_CUDA(cudaEventCreate(&e2));
  CHECK_CUDA(cudaEventCreate(&e3));
  float fwd_ms = 0, blk_ms = 0, inv_ms = 0;
  for (int64_t i = 0; i < repeat; i++) {
    float ms;
    CHECK_CUDA(cudaEventRecord(e0));
    forward_transform(S, S.p_in, S.p_e1);
    CHECK_CUDA(cudaEventRecord(e1));
    block_solve(S);
    CHECK_CUDA(cudaEventRecord(e2));
    inverse_transform(S, S.p_c, S.p_out);
    CHECK_CUDA(cudaEventRecord(e3));
    CHECK_CUDA(cudaEventSynchronize(e3));
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1)); fwd_ms += ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e1, e2)); blk_ms += ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e2, e3)); inv_ms += ms;
  }
  printf("  forward transform : %f (us)\n", fwd_ms * 1e3 / repeat);
  printf("  mode block solve  : %f (us)\n", blk_ms * 1e3 / repeat);
  printf("  inverse transform : %f (us)\n", inv_ms * 1e3 / repeat);

  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  CHECK_CUDA(cudaEventDestroy(e2));
  CHECK_CUDA(cudaEventDestroy(e3));

  double *bufs[] = {S.d_in, S.d_t, S.d_p, S.d_e1, S.d_out, S.d_r, S.d_c, S.d_blocks,
                    d_Vt, d_Ut, d_Vt_T, d_Ut_T, d_Vz, d_Uz, d_Vz_T, d_Uz_T};
  for (double *p : bufs) CHECK_CUDA(cudaFree(p));
  double **ptrs[] = {S.p_in, S.p_t, S.p_p, S.p_e1, S.p_c, S.p_out,
                     S.p_theta_fwd, S.p_theta_inv, S.p_z_fwd, S.p_z_inv};
  for (double **p : ptrs) CHECK_CUDA(cudaFree(p));
  CHECK_CUBLAS(cublasDestroy(S.handle));

  const bool ok = res < 1e-9;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
