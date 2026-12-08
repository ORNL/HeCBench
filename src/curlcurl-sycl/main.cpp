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
#include <sycl/sycl.hpp>
#ifdef USE_ONEMATH
#include <oneapi/math.hpp>
namespace onelib = oneapi::math;
#else
#include <oneapi/mkl.hpp>
namespace onelib = oneapi::mkl;
#endif
#include "reference.h"

// Transposes go through TILE x TILE tiles in local memory so that loads and stores coalesce
#define TILE 32
#define TILE_ROWS 8

// Launches are capped at this many work-groups per dimension; the kernels loop over the rest
static const int64_t max_grid = 65535;

// C_b = A_b^T for every matrix in the batch. A_b is x_m x x_n with column stride lda and row
// stride in_stride; C_b has leading dimension x_n. Subdomain edges are at most 32, so in-matrix
// indices fit in int, except col * lda, which spans all subdomains when reading the block-solve
// output.
static void batched_transpose(sycl::queue &q, const double *const *__restrict input_ptrs,
                              double *const *__restrict output_ptrs, const int x_m,
                              const int x_n, const int64_t lda, const int in_stride,
                              const int64_t batch_count)
{
  // dimension 2 maps to the fastest (x) grid dimension, which has the largest limit
  const sycl::range<3> groups((x_m + TILE - 1) / TILE, (x_n + TILE - 1) / TILE,
                              std::min(batch_count, max_grid));
  const sycl::range<3> local(1, TILE_ROWS, TILE);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<double, 2> tile(sycl::range<2>(TILE, TILE + 1), h);
    h.parallel_for(sycl::nd_range<3>(groups * local, local), [=](sycl::nd_item<3> it) {
      const int tx = it.get_local_id(2), ty = it.get_local_id(1);
      const int c0 = it.get_group(1) * TILE;
      const int r0 = it.get_group(0) * TILE;
      for (int64_t b = it.get_group(2); b < batch_count; b += it.get_group_range(2)) {
        const double *in = input_ptrs[b];
        double *out = output_ptrs[b];
        for (int j = ty; j < TILE; j += TILE_ROWS) {
          const int row = r0 + tx, col = c0 + j;
          if (row < x_m && col < x_n) tile[j][tx] = in[col * lda + row * in_stride];
        }
        sycl::group_barrier(it.get_group());
        for (int j = ty; j < TILE; j += TILE_ROWS) {
          const int row = r0 + j, col = c0 + tx;
          if (row < x_m && col < x_n) out[row * x_n + col] = tile[tx][j];
        }
        sycl::group_barrier(it.get_group());
      }
    });
  });
}

// [comp][sub][pn] -> [mode][sub][3 nr], so that each mode's block-solve operand is one
// contiguous (3 nr) x count matrix. One work-item per point of a subdomain, looping over
// subdomains.
static void interleave_batch_kernel(sycl::queue &q, const double *__restrict d_E1p,
                                    const double *__restrict d_F1p,
                                    const double *__restrict d_G1p, double *__restrict d_r,
                                    const int nr, const int pn, const int64_t count)
{
  const int64_t threads = 256;
  // dimension 1 maps to the fastest (x) grid dimension
  const sycl::range<2> groups(std::min(count, max_grid), (pn + threads - 1) / threads);
  const sycl::range<2> local(1, threads);
  q.parallel_for(sycl::nd_range<2>(groups * local, local), [=](sycl::nd_item<2> it) {
    const int i = it.get_global_id(1);
    if (i >= pn) return;
    const int r = i % nr, mode = i / nr;
    const int64_t bd = 3 * nr;
    for (int64_t s = it.get_group(0); s < count; s += it.get_group_range(0)) {
      const int64_t src = s * pn + i;
      double *dst = d_r + (mode * count + s) * bd + 3 * r;
      dst[0] = d_E1p[src];
      dst[1] = d_F1p[src];
      dst[2] = d_G1p[src];
    }
  });
}

// Group parameters of a single-group pointer-array gemm_batch. The backends may read them
// after gemm_batch returns, so they must outlive every call.
struct GemmGroup {
  onelib::transpose transa[1], transb[1];
  int64_t m[1], n[1], k[1], lda[1], ldb[1], ldc[1], size[1];
  double alpha[1], beta[1];
};

static void set_group(GemmGroup &G, onelib::transpose ta, onelib::transpose tb, int64_t m, int64_t n,
                      int64_t k, double alpha, int64_t lda, int64_t ldb, double beta, int64_t ldc, int64_t batch)
{
  G.transa[0] = ta; G.transb[0] = tb;
  G.m[0] = m; G.n[0] = n; G.k[0] = k;
  G.lda[0] = lda; G.ldb[0] = ldb; G.ldc[0] = ldc; G.size[0] = batch;
  G.alpha[0] = alpha; G.beta[0] = beta;
}

// Pointer-array batched GEMM as a single group, like cublasDgemmBatched
// (oneMath takes the A and B pointer arrays as const double **, which needs a cast)
static void dgemm_batched(sycl::queue &q, GemmGroup &G, double **A, double **B, double **C)
{
  onelib::blas::column_major::gemm_batch(q, G.transa, G.transb, G.m, G.n, G.k, G.alpha,
                                         (const double **)A, G.lda, (const double **)B, G.ldb,
                                         G.beta, C, G.ldc, 1, G.size);
}

struct Solver {
  int64_t nr, nt, nz, count, pn;
  sycl::queue *q;
  // theta and z transform GEMMs; forward and inverse differ only in the matrix pointers
  GemmGroup g_theta, g_z;
  // field buffers, component-major [comp][sub][pn]
  double *d_in, *d_t, *d_p, *d_e1, *d_out, *d_blocks;
  // mode-major buffers [mode][sub][3 nr] around the block solve
  double *d_r, *d_c;
  // per (sub, comp) pointer arrays, index 3 * sub + comp; p_c points into the mode-major d_c
  double **p_in, **p_t, **p_p, **p_e1, **p_c, **p_out;
  double **p_theta_fwd, **p_z_fwd, **p_theta_inv, **p_z_inv;
};

static void setup_transform_gemms(Solver &S)
{
  const double one = 1.0, zero = 0.0;
  const int64_t nb = 3 * S.count;
  const auto T = onelib::transpose::trans;
  set_group(S.g_theta, T, T, S.nr * S.nz, S.nt, S.nt, one, S.nt, S.nt, zero, S.nr * S.nz, nb);
  set_group(S.g_z, T, T, S.nr * S.nt, S.nz, S.nz, one, S.nz, S.nz, zero, S.nr * S.nt, nb);
}

static void forward_transform(Solver &S, double *const *in, double **out)
{
  const int64_t nb = 3 * S.count;

  // r: layout (r, theta, z) -> (theta, z, r)
  batched_transpose(*S.q, in, S.p_t, S.nr, S.nt * S.nz, S.nr, 1, nb);
  // theta: (theta, z, r) -> (z, r, theta)
  dgemm_batched(*S.q, S.g_theta, S.p_t, S.p_theta_fwd, S.p_p);
  // z: (z, r, theta) -> (r, theta, z)
  dgemm_batched(*S.q, S.g_z, S.p_p, S.p_z_fwd, out);
}

static void inverse_transform(Solver &S, double *const *in, double **out)
{
  const int64_t nb = 3 * S.count;

  // the input is the mode-major block-solve output: rows (r) are 3 elements apart and
  // columns (modes) are count * 3 nr elements apart
  batched_transpose(*S.q, in, S.p_t, S.nr, S.nt * S.nz, 3 * S.nr * S.count, 3, nb);
  dgemm_batched(*S.q, S.g_theta, S.p_t, S.p_theta_inv, S.p_p);
  dgemm_batched(*S.q, S.g_z, S.p_p, S.p_z_inv, out);
}

static void block_solve(Solver &S)
{
  const double one = 1.0, zero = 0.0;
  const int64_t cs = S.count * S.pn;
  const int64_t bd = 3 * S.nr;
  const int64_t modes = S.nt * S.nz;
  const auto N = onelib::transpose::nontrans;

  interleave_batch_kernel(*S.q, S.d_e1, S.d_e1 + cs, S.d_e1 + 2 * cs, S.d_r, S.nr, S.pn,
                          S.count);
  // d_r / d_c are [mode][subdomain][3 nr]: one (3 nr) x count GEMM operand per mode
  onelib::blas::column_major::gemm_batch(*S.q, N, N, bd, S.count, bd, one, S.d_blocks, bd,
                                         bd * bd, S.d_r, bd, bd * S.count, zero, S.d_c, bd,
                                         bd * S.count, modes);
}

static void fast_solve(Solver &S)
{
  forward_transform(S, S.p_in, S.p_e1);
  block_solve(S);
  inverse_transform(S, S.p_c, S.p_out);
}

static double **make_ptrs(sycl::queue &q, double *base, int64_t count, int64_t pn)
{
  std::vector<double *> h(3 * count);
  for (int64_t s = 0; s < count; s++)
    for (int64_t c = 0; c < 3; c++) h[3 * s + c] = base + (c * count + s) * pn;
  double **d = sycl::malloc_device<double *>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(double *)).wait();
  return d;
}

// pointer per (sub, comp) to the first element of that subdomain and component in a
// [mode][sub][3 nr] buffer
static double **make_mode_major_ptrs(sycl::queue &q, double *base, int64_t count, int64_t nr)
{
  std::vector<double *> h(3 * count);
  for (int64_t s = 0; s < count; s++)
    for (int64_t c = 0; c < 3; c++) h[3 * s + c] = base + 3 * nr * s + c;
  double **d = sycl::malloc_device<double *>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(double *)).wait();
  return d;
}

// matrix pointer per (sub, comp): the component listed in `alt` uses matrix b, the others a
static double **make_matrix_ptrs(sycl::queue &q, double *a, double *b, int64_t alt, int64_t count)
{
  std::vector<double *> h(3 * count);
  for (int64_t s = 0; s < count; s++)
    for (int64_t c = 0; c < 3; c++) h[3 * s + c] = (c == alt) ? b : a;
  double **d = sycl::malloc_device<double *>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(double *)).wait();
  return d;
}

static double *upload(sycl::queue &q, const std::vector<double> &h)
{
  double *d = sycl::malloc_device<double>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(double)).wait();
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

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  Solver S;
  S.nr = nr; S.nt = nt; S.nz = nz; S.count = count; S.pn = pn;
  S.q = &q;
  setup_transform_gemms(S);

  S.d_in = upload(q, b);
  S.d_t = sycl::malloc_device<double>(field, q);
  S.d_p = sycl::malloc_device<double>(field, q);
  S.d_e1 = sycl::malloc_device<double>(field, q);
  S.d_out = sycl::malloc_device<double>(field, q);
  S.d_r = sycl::malloc_device<double>(field, q);
  S.d_c = sycl::malloc_device<double>(field, q);
  S.d_blocks = upload(q, blocks);

  S.p_in = make_ptrs(q, S.d_in, count, pn);
  S.p_t = make_ptrs(q, S.d_t, count, pn);
  S.p_p = make_ptrs(q, S.d_p, count, pn);
  S.p_e1 = make_ptrs(q, S.d_e1, count, pn);
  S.p_c = make_mode_major_ptrs(q, S.d_c, count, nr);
  S.p_out = make_ptrs(q, S.d_out, count, pn);

  // theta: E, G use V_theta and F uses U_theta; z: E, F use V_z and G uses U_z
  double *d_Vt = upload(q, Vt), *d_Ut = upload(q, Ut), *d_Vt_T = upload(q, Vt_T),
         *d_Ut_T = upload(q, Ut_T);
  double *d_Vz = upload(q, Vz), *d_Uz = upload(q, Uz), *d_Vz_T = upload(q, Vz_T),
         *d_Uz_T = upload(q, Uz_T);
  S.p_theta_fwd = make_matrix_ptrs(q, d_Vt_T, d_Ut_T, 1, count);
  S.p_theta_inv = make_matrix_ptrs(q, d_Vt, d_Ut, 1, count);
  S.p_z_fwd = make_matrix_ptrs(q, d_Vz_T, d_Uz_T, 2, count);
  S.p_z_inv = make_matrix_ptrs(q, d_Vz, d_Uz, 2, count);

  // warmup and verification
  fast_solve(S);
  q.wait();
  q.memcpy(x.data(), S.d_out, field * sizeof(double)).wait();
  const double res = max_relative_residual(nr, nt, nz, count, alpha, dr, dtheta, dz, g, b, x);
  printf("Max relative residual ||Ax - b|| / ||b||: %e\n", res);

  ts = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < repeat; i++) fast_solve(S);
  q.wait();
  te = std::chrono::steady_clock::now();
  const double avg_us = std::chrono::duration<double, std::micro>(te - ts).count() / repeat;

  const double flops = 2.0 * 2.0 * 3.0 * count * pn * (nt + nz) + 2.0 * bd * bd * count * modes;
  printf("Average execution time of the fast solve: %f (us)\n", avg_us);
  printf("Performance: %.2f GFLOP/s\n", flops / (avg_us * 1e3));

  // phase timing with a host timer and a queue wait after each phase
  double fwd_us = 0, blk_us = 0, inv_us = 0;
  for (int64_t i = 0; i < repeat; i++) {
    auto t0 = std::chrono::steady_clock::now();
    forward_transform(S, S.p_in, S.p_e1);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    block_solve(S);
    q.wait();
    auto t2 = std::chrono::steady_clock::now();
    inverse_transform(S, S.p_c, S.p_out);
    q.wait();
    auto t3 = std::chrono::steady_clock::now();
    fwd_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    blk_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    inv_us += std::chrono::duration<double, std::micro>(t3 - t2).count();
  }
  printf("  forward transform : %f (us)\n", fwd_us / repeat);
  printf("  mode block solve  : %f (us)\n", blk_us / repeat);
  printf("  inverse transform : %f (us)\n", inv_us / repeat);

  double *bufs[] = {S.d_in, S.d_t, S.d_p, S.d_e1, S.d_out, S.d_r, S.d_c, S.d_blocks,
                    d_Vt, d_Ut, d_Vt_T, d_Ut_T, d_Vz, d_Uz, d_Vz_T, d_Uz_T};
  for (double *p : bufs) sycl::free(p, q);
  double **ptrs[] = {S.p_in, S.p_t, S.p_p, S.p_e1, S.p_c, S.p_out,
                     S.p_theta_fwd, S.p_theta_inv, S.p_z_fwd, S.p_z_inv};
  for (double **p : ptrs) sycl::free(p, q);

  const bool ok = res < 1e-9;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
