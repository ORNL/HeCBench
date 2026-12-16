#ifndef CURLCURL_REFERENCE_H
#define CURLCURL_REFERENCE_H

// Host-side setup and verification for the cylindrical fast subdomain solver
// of TokaGLINT (https://doi.org/10.5281/zenodo.20374917).
//
// The subdomain system is the metric-weighted CN-FDTD curl-curl system
//   E + alpha * Q curl_bw( Q curl_fw E ) = b,  Q = diag(g, 1/g, g), g = r0 / r
// on an (nr x ntheta x nz) logical grid with truncated forward differences.
// All dense matrices are column-major: A(row, col) = A[col * n + row].
//
// All sizes and indices are int64_t so that very large device memories can be addressed.

#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

// Truncated forward-difference matrix: (D x)_i = x_{i+1} - x_i, (D x)_{n-1} = -x_{n-1}
static void forward_difference(int64_t n, std::vector<double> &D)
{
  D.assign(n * n, 0.0);
  for (int64_t i = 0; i < n; i++) {
    D[i * n + i] = -1.0;
    if (i < n - 1) D[(i + 1) * n + i] = 1.0;
  }
}

// D = U diag(s) V^T via a cyclic Jacobi eigensolver on D^T D, then U = D V / s.
// Computing U from V keeps the sign convention D V = U S that the block solve relies on.
static void difference_svd(int64_t n, std::vector<double> &U, std::vector<double> &V,
                           std::vector<double> &s)
{
  std::vector<double> D;
  forward_difference(n, D);

  std::vector<double> A(n * n, 0.0);
  for (int64_t c = 0; c < n; c++)
    for (int64_t r = 0; r < n; r++) {
      double sum = 0.0;
      for (int64_t k = 0; k < n; k++) sum += D[r * n + k] * D[c * n + k];
      A[c * n + r] = sum;
    }

  V.assign(n * n, 0.0);
  for (int64_t i = 0; i < n; i++) V[i * n + i] = 1.0;

  for (int64_t sweep = 0; sweep < 100; sweep++) {
    double off = 0.0;
    for (int64_t q = 0; q < n; q++)
      for (int64_t p = 0; p < q; p++) off += A[q * n + p] * A[q * n + p];
    if (off < 1e-30) break;

    for (int64_t p = 0; p < n - 1; p++)
      for (int64_t q = p + 1; q < n; q++) {
        const double apq = A[q * n + p];
        if (std::fabs(apq) < 1e-300) continue;
        const double app = A[p * n + p];
        const double aqq = A[q * n + q];
        const double theta = 0.5 * (aqq - app) / apq;
        const double t = (theta >= 0 ? 1.0 : -1.0) /
                         (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double sn = t * c;
        for (int64_t k = 0; k < n; k++) {
          const double akp = A[p * n + k];
          const double akq = A[q * n + k];
          A[p * n + k] = c * akp - sn * akq;
          A[q * n + k] = sn * akp + c * akq;
        }
        for (int64_t k = 0; k < n; k++) {
          const double apk = A[k * n + p];
          const double aqk = A[k * n + q];
          A[k * n + p] = c * apk - sn * aqk;
          A[k * n + q] = sn * apk + c * aqk;
        }
        for (int64_t k = 0; k < n; k++) {
          const double vkp = V[p * n + k];
          const double vkq = V[q * n + k];
          V[p * n + k] = c * vkp - sn * vkq;
          V[q * n + k] = sn * vkp + c * vkq;
        }
      }
  }

  s.resize(n);
  U.assign(n * n, 0.0);
  for (int64_t j = 0; j < n; j++) {
    s[j] = std::sqrt(A[j * n + j]);
    for (int64_t r = 0; r < n; r++) {
      double sum = 0.0;
      for (int64_t k = 0; k < n; k++) sum += D[k * n + r] * V[j * n + k];
      U[j * n + r] = sum / s[j];
    }
  }
}

static void transpose_square(int64_t n, const std::vector<double> &A, std::vector<double> &At)
{
  At.resize(n * n);
  for (int64_t c = 0; c < n; c++)
    for (int64_t r = 0; r < n; r++) At[r * n + c] = A[c * n + r];
}

static void matmul(int64_t n, const std::vector<double> &A, const std::vector<double> &B,
                   std::vector<double> &C)
{
  C.assign(n * n, 0.0);
  for (int64_t c = 0; c < n; c++)
    for (int64_t r = 0; r < n; r++) {
      double sum = 0.0;
      for (int64_t k = 0; k < n; k++) sum += A[k * n + r] * B[c * n + k];
      C[c * n + r] = sum;
    }
}

// dest(3*row + row_blk, 3*col + col_blk) = c1 * src1(row, col) + c2 * src2(row, col) + c_I * delta
static void assign_block(double *dest, const double *src1, double c1, const double *src2,
                         double c2, double c_I, int64_t N, int64_t row_blk, int64_t col_blk)
{
  const int64_t ld = 3 * N;
  for (int64_t col = 0; col < N; col++)
    for (int64_t row = 0; row < N; row++) {
      double val = (src1 ? c1 * src1[col * N + row] : 0.0) +
                   (src2 ? c2 * src2[col * N + row] : 0.0);
      if (row == col) val += c_I;
      dest[(col * 3 + col_blk) * ld + (row * 3 + row_blk)] = val;
    }
}

// In-place Gauss-Jordan inversion with partial pivoting
static bool invert_inplace(int64_t n, double *A, std::vector<double> &work)
{
  work.assign(n * n, 0.0);
  for (int64_t i = 0; i < n; i++) work[i * n + i] = 1.0;
  for (int64_t c = 0; c < n; c++) {
    int64_t piv = c;
    double best = std::fabs(A[c * n + c]);
    for (int64_t r = c + 1; r < n; r++)
      if (std::fabs(A[c * n + r]) > best) {
        best = std::fabs(A[c * n + r]);
        piv = r;
      }
    if (best < 1e-300) return false;
    if (piv != c)
      for (int64_t k = 0; k < n; k++) {
        std::swap(A[k * n + c], A[k * n + piv]);
        std::swap(work[k * n + c], work[k * n + piv]);
      }
    const double inv = 1.0 / A[c * n + c];
    for (int64_t k = 0; k < n; k++) {
      A[k * n + c] *= inv;
      work[k * n + c] *= inv;
    }
    for (int64_t r = 0; r < n; r++) {
      if (r == c) continue;
      const double f = A[c * n + r];
      if (f == 0.0) continue;
      for (int64_t k = 0; k < n; k++) {
        A[k * n + r] -= f * A[k * n + c];
        work[k * n + r] -= f * work[k * n + c];
      }
    }
  }
  for (int64_t i = 0; i < n * n; i++) A[i] = work[i];
  return true;
}

// Port of computeDD: for every (theta, z) mode m = j + ntheta * k, build the
// (3 nr) x (3 nr) block I + alpha * DD with interleaved (E, F, G) ordering and invert it.
static void build_mode_blocks(int64_t nr, int64_t ntheta, int64_t nz, double alpha, double dr,
                              double dtheta, double dz, const std::vector<double> &g,
                              const std::vector<double> &s_theta,
                              const std::vector<double> &s_z, std::vector<double> &blocks)
{
  const int64_t N = nr;
  std::vector<double> mg(N * N, 0.0), img(N * N, 0.0);
  for (int64_t i = 0; i < N; i++) {
    mg[i * N + i] = g[i];
    img[i * N + i] = 1.0 / g[i];
  }

  std::vector<double> fw, bw;
  forward_difference(N, fw);
  transpose_square(N, fw, bw);
  for (auto &v : bw) v = -v;

  std::vector<double> mg2, mg2_fw, img_bw, img_bw_mg, img_bw_mg_fw, mg_bw, mg_bw_img, mg_bw_img_fw;
  matmul(N, mg, mg, mg2);
  matmul(N, mg2, fw, mg2_fw);
  matmul(N, img, bw, img_bw);
  matmul(N, img_bw, mg, img_bw_mg);
  matmul(N, img_bw_mg, fw, img_bw_mg_fw);
  matmul(N, mg, bw, mg_bw);
  matmul(N, mg_bw, img, mg_bw_img);
  matmul(N, mg_bw_img, fw, mg_bw_img_fw);

  const int64_t bd = 3 * N;
  const int64_t belems = bd * bd;
  blocks.assign(ntheta * nz * belems, 0.0);
  std::vector<double> work;

  int64_t m = 0;
  for (int64_t k = 0; k < nz; k++) {
    const double sk = s_z[k] / dz;
    for (int64_t j = 0; j < ntheta; j++, m++) {
      const double sj = s_theta[j] / dtheta;
      double *DD = blocks.data() + m * belems;

      assign_block(DD, mg2.data(), sj * sj, nullptr, 0.0, sk * sk, N, 0, 0);
      assign_block(DD, mg2_fw.data(), -sj / dr, nullptr, 0.0, 0.0, N, 0, 1);
      assign_block(DD, fw.data(), -sk / dr, nullptr, 0.0, 0.0, N, 0, 2);

      assign_block(DD, img_bw_mg.data(), sj / dr, nullptr, 0.0, 0.0, N, 1, 0);
      assign_block(DD, img_bw_mg_fw.data(), -1.0 / (dr * dr), nullptr, 0.0, sk * sk, N, 1, 1);
      assign_block(DD, nullptr, 0.0, nullptr, 0.0, -sk * sj, N, 1, 2);

      assign_block(DD, mg_bw_img.data(), sk / dr, nullptr, 0.0, 0.0, N, 2, 0);
      assign_block(DD, mg2.data(), -sj * sk, nullptr, 0.0, 0.0, N, 2, 1);
      assign_block(DD, mg2.data(), sj * sj, mg_bw_img_fw.data(), -1.0 / (dr * dr), 0.0, N, 2, 2);

      for (int64_t i = 0; i < belems; i++) DD[i] *= alpha;
      for (int64_t i = 0; i < bd; i++) DD[i * bd + i] += 1.0;

      if (!invert_inplace(bd, DD, work)) {
        fprintf(stderr, "Mode block %" PRId64 " is singular\n", m);
        exit(1);
      }
    }
  }
}

// y = A x for one subdomain, applied directly as a stencil in physical space.
// Each field component is stored with r fastest: idx = i + nr * (j + ntheta * k).
static void apply_curlcurl(int64_t nr, int64_t ntheta, int64_t nz, double alpha, double dr, double dtheta,
                           double dz, const std::vector<double> &g, const double *E,
                           const double *F, const double *G, double *oE, double *oF, double *oG)
{
  const int64_t pn = nr * ntheta * nz;
  auto id = [&](int64_t i, int64_t j, int64_t k) { return i + nr * (j + ntheta * k); };

  auto fwd = [&](const double *x, int64_t axis, int64_t i, int64_t j, int64_t k) {
    const int64_t n = axis == 0 ? nr : (axis == 1 ? ntheta : nz);
    const double h = axis == 0 ? dr : (axis == 1 ? dtheta : dz);
    const int64_t p = axis == 0 ? i : (axis == 1 ? j : k);
    const double xn = x[id(i, j, k)];
    double xp = 0.0;
    if (p < n - 1) xp = x[id(i + (axis == 0), j + (axis == 1), k + (axis == 2))];
    return (xp - xn) / h;
  };
  auto bwd = [&](const double *y, int64_t axis, int64_t i, int64_t j, int64_t k) {
    const double h = axis == 0 ? dr : (axis == 1 ? dtheta : dz);
    const int64_t p = axis == 0 ? i : (axis == 1 ? j : k);
    const double yn = y[id(i, j, k)];
    double ym = 0.0;
    if (p > 0) ym = y[id(i - (axis == 0), j - (axis == 1), k - (axis == 2))];
    return (yn - ym) / h;
  };

  std::vector<double> WX(pn), WY(pn), WZ(pn);
  for (int64_t k = 0; k < nz; k++)
    for (int64_t j = 0; j < ntheta; j++)
      for (int64_t i = 0; i < nr; i++) {
        const int64_t c = id(i, j, k);
        WX[c] = g[i] * (fwd(G, 1, i, j, k) - fwd(F, 2, i, j, k));
        WY[c] = (fwd(E, 2, i, j, k) - fwd(G, 0, i, j, k)) / g[i];
        WZ[c] = g[i] * (fwd(F, 0, i, j, k) - fwd(E, 1, i, j, k));
      }

  for (int64_t k = 0; k < nz; k++)
    for (int64_t j = 0; j < ntheta; j++)
      for (int64_t i = 0; i < nr; i++) {
        const int64_t c = id(i, j, k);
        oE[c] = E[c] + alpha * g[i] * (bwd(WZ.data(), 1, i, j, k) - bwd(WY.data(), 2, i, j, k));
        oF[c] = F[c] + alpha / g[i] * (bwd(WX.data(), 2, i, j, k) - bwd(WZ.data(), 0, i, j, k));
        oG[c] = G[c] + alpha * g[i] * (bwd(WY.data(), 0, i, j, k) - bwd(WX.data(), 1, i, j, k));
      }
}

// Max over subdomains of ||A x - b|| / ||b||. Buffers are component-major: [comp][sub][pn].
static double max_relative_residual(int64_t nr, int64_t ntheta, int64_t nz, int64_t count, double alpha,
                                    double dr, double dtheta, double dz,
                                    const std::vector<double> &g, const std::vector<double> &b,
                                    const std::vector<double> &x)
{
  const int64_t pn = nr * ntheta * nz;
  const int64_t cs = count * pn;
  std::vector<double> y(3 * pn);
  double worst = 0.0;
  for (int64_t s = 0; s < count; s++) {
    const int64_t o = s * pn;
    apply_curlcurl(nr, ntheta, nz, alpha, dr, dtheta, dz, g, &x[o], &x[cs + o], &x[2 * cs + o],
                   &y[0], &y[pn], &y[2 * pn]);
    double rr = 0.0, bb = 0.0;
    for (int64_t c = 0; c < 3; c++)
      for (int64_t i = 0; i < pn; i++) {
        const double bi = b[c * cs + o + i];
        const double d = y[c * pn + i] - bi;
        rr += d * d;
        bb += bi * bi;
      }
    const double rel = std::sqrt(rr / bb);
    // NaN compares false against worst and would otherwise be ignored.
    if (!std::isfinite(rel)) return std::numeric_limits<double>::infinity();
    if (rel > worst) worst = rel;
  }
  return worst;
}

#endif
