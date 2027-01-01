#include <omp.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

// Pinhole camera with fixed intrinsics
#pragma omp declare target
constexpr float kFocal = 500.f;
constexpr float kCx = 320.f;
constexpr float kCy = 240.f;
constexpr int kBlock = 256;         // threads per team for all kernels
constexpr int kTile = 32;           // block size of the blocked Cholesky (power of 2)
constexpr int kSchurTile = 32;      // output & K tile size for tiled build_schur SGEMM
constexpr int kMaxLmIters = 20;      // max Levenberg-Marquardt iterations per solve
constexpr int kMaxVisCams = 12;      // sparse co-visibility window size (cameras per point)
constexpr float kLambda0 = 1e-3f;    // initial damping
constexpr float kPassRmse = 1e-2f;   // final reprojection RMSE (px) to pass
constexpr float kNearPlane = 1e-3f;  // cuVSLAM near-plane depth guard (IsDepthInFront)
constexpr float kRobustDelta = 25.f; // Student-t robustifier scale (px^2)
constexpr float kRelTol = 1e-6f;     // cuVSLAM relative cost convergence threshold

struct alignas(16) Float4 {
  float x, y, z, w;
};

struct CostStats {
  float robust_cost;
  float sq_err;
  float pred_reduction;
  int num_skipped;
  int chol_fail;
};

inline int cam_start(int p, int C, int P, int K_vis) {
  return (C > K_vis) ? static_cast<int>((static_cast<size_t>(p) * (C - K_vis + 1)) / P) : 0;
}

inline float student_loss(float r_sq) {
  return (kRobustDelta + 1.f) * log1pf(r_sq / kRobustDelta);
}

inline float d_student_loss(float r_sq) {
  return (kRobustDelta + 1.f) / (kRobustDelta + r_sq);
}

inline void transform_point(const float* __restrict__ pose, const float* __restrict__ X,
                            float& xc, float& yc, float& zc) {
  xc = pose[0] * X[0] + pose[1] * X[1] + pose[2] * X[2] + pose[9];
  yc = pose[3] * X[0] + pose[4] * X[1] + pose[5] * X[2] + pose[10];
  zc = pose[6] * X[0] + pose[7] * X[1] + pose[8] * X[2] + pose[11];
}

// Analytic projection and SE(3) left-perturbation Jacobians w.r.t. camera twist (2x6)
// and 3D point (2x3), with near-plane depth guard (cuVSLAM sba_v1).
inline bool project_and_jacobians(const float* __restrict__ pose, const float* __restrict__ X,
                                  float& u, float& v, float* __restrict__ Jc,
                                  float* __restrict__ Jp) {
  float xc, yc, zc;
  transform_point(pose, X, xc, yc, zc);
  if (zc <= kNearPlane) return false;

  const float iz = 1.f / zc;
  const float fiz = kFocal * iz;
  u = fiz * xc + kCx;
  v = fiz * yc + kCy;

  const float du_dx = fiz, du_dz = -fiz * xc * iz;
  const float dv_dy = fiz, dv_dz = -fiz * yc * iz;

  Jc[0] = du_dz * yc;
  Jc[1] = du_dx * zc - du_dz * xc;
  Jc[2] = -du_dx * yc;
  Jc[3] = du_dx;
  Jc[4] = 0.f;
  Jc[5] = du_dz;

  Jc[6] = dv_dz * yc - dv_dy * zc;
  Jc[7] = -dv_dz * xc;
  Jc[8] = dv_dy * xc;
  Jc[9] = 0.f;
  Jc[10] = dv_dy;
  Jc[11] = dv_dz;

  #pragma unroll
  for (int k = 0; k < 3; ++k) {
    Jp[0 * 3 + k] = du_dx * pose[0 * 3 + k] + du_dz * pose[2 * 3 + k];
    Jp[1 * 3 + k] = dv_dy * pose[1 * 3 + k] + dv_dz * pose[2 * 3 + k];
  }
  return true;
}

inline void swap_f(float& a, float& b) {
  const float t = a;
  a = b;
  b = t;
}

// Pivoted 3x3 symmetric LDLT inversion (cuVSLAM cuda_sba_common.h)
inline void inv3_ldlt(const float* __restrict__ m, float* __restrict__ o) {
  float a00 = m[0];
  float a10 = m[3], a11 = m[4];
  float a20 = m[6], a21 = m[7], a22 = m[8];

  bool p01 = false, p02 = false, p12 = false;
  const float d0 = fabsf(a00), d1 = fabsf(a11), d2 = fabsf(a22);
  if (fmaxf(d1, d2) > d0) {
    if (d1 > d2) {
      swap_f(a20, a21);
      swap_f(a00, a11);
      p01 = true;
    } else {
      swap_f(a00, a22);
      swap_f(a10, a21);
      p02 = true;
    }
  }

  const float max_diag = fmaxf(fabsf(a00), fmaxf(fabsf(a11), fabsf(a22)));
  const float eps = 1e-12f * max_diag;

  a00 = fmaxf(a00, 0.f);
  const float l10 = (a00 > eps) ? (a10 / a00) : 0.f;
  const float l20 = (a00 > eps) ? (a20 / a00) : 0.f;

  float s11 = a11 - l10 * l10 * a00;
  float s22 = a22 - l20 * l20 * a00;
  float u10 = l10, u20 = l20;
  if (fabsf(s22) > fabsf(s11)) {
    swap_f(u10, u20);
    swap_f(s11, s22);
    p12 = true;
  }

  const float dd1 = fmaxf(s11, 0.f);
  const float l21 = (dd1 > eps) ? ((a21 - u20 * u10 * a00) / dd1) : 0.f;
  const float dd2 = fmaxf(s22 - l21 * l21 * dd1, 0.f);

  const float di0 = (a00 > eps) ? (1.f / a00) : 0.f;
  const float di1 = (dd1 > eps) ? (1.f / dd1) : 0.f;
  const float di2 = (dd2 > eps) ? (1.f / dd2) : 0.f;

  auto solve_col = [&](float b0, float b1, float b2, float& x0, float& x1, float& x2) {
    if (p01) swap_f(b0, b1);
    if (p02) swap_f(b0, b2);
    if (p12) swap_f(b1, b2);

    const float y0 = b0;
    const float y1 = b1 - y0 * u10;
    const float y2 = b2 - y0 * u20 - y1 * l21;

    const float z0 = y0 * di0;
    const float z1 = y1 * di1;
    const float z2 = y2 * di2;

    x2 = z2;
    x1 = z1 - x2 * l21;
    x0 = z0 - x1 * u10 - x2 * u20;

    if (p12) swap_f(x1, x2);
    if (p02) swap_f(x0, x2);
    if (p01) swap_f(x0, x1);
  };

  float c0, c1, c2;
  solve_col(1.f, 0.f, 0.f, c0, c1, c2);
  o[0] = c0; o[3] = c1; o[6] = c2;
  solve_col(0.f, 1.f, 0.f, c0, c1, c2);
  o[1] = c0; o[4] = c1; o[7] = c2;
  solve_col(0.f, 0.f, 1.f, c0, c1, c2);
  o[2] = c0; o[5] = c1; o[8] = c2;
}
#pragma omp end declare target

// Host-side Rodrigues rotation matrix
void host_rot_matrix(const float* rv, float* R) {
  const float th = std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]);
  if (th < 1e-6f) {
    R[0] = 1.f;    R[1] = -rv[2]; R[2] = rv[1];
    R[3] = rv[2];  R[4] = 1.f;    R[5] = -rv[0];
    R[6] = -rv[1]; R[7] = rv[0];  R[8] = 1.f;
    return;
  }
  const float kx = rv[0] / th, ky = rv[1] / th, kz = rv[2] / th;
  const float c = std::cos(th), s = std::sin(th), omc = 1.f - c;
  R[0] = c + kx * kx * omc;      R[1] = kx * ky * omc - kz * s; R[2] = kx * kz * omc + ky * s;
  R[3] = ky * kx * omc + kz * s; R[4] = c + ky * ky * omc;      R[5] = ky * kz * omc - kx * s;
  R[6] = kz * kx * omc - ky * s; R[7] = kz * ky * omc + kx * s; R[8] = c + kz * kz * omc;
}

void host_project(const float* pose, const float* X, float& u, float& v) {
  const float xc = pose[0] * X[0] + pose[1] * X[1] + pose[2] * X[2] + pose[9];
  const float yc = pose[3] * X[0] + pose[4] * X[1] + pose[5] * X[2] + pose[10];
  const float zc = pose[6] * X[0] + pose[7] * X[1] + pose[8] * X[2] + pose[11];
  u = kFocal * xc / zc + kCx;
  v = kFocal * yc / zc + kCy;
}

// Squared reprojection error of the final poses and points, evaluated on the host so that the
// check does not depend on the cost kernel
double host_sq_err(const std::vector<float>& pose, const std::vector<float>& pts,
                   const std::vector<float>& uobs, int C, int P, int K_vis) {
  const size_t nobs = static_cast<size_t>(P) * K_vis;
  double sq_err = 0.0;
  for (int p = 0; p < P; ++p) {
    const int cs = cam_start(p, C, P, K_vis);
    for (int k_obs = 0; k_obs < K_vis; ++k_obs) {
      float u, v;
      host_project(&pose[12 * (cs + k_obs)], &pts[3 * p], u, v);
      const size_t oi = static_cast<size_t>(k_obs) * P + p;
      const double r0 = uobs[oi] - u;
      const double r1 = uobs[nobs + oi] - v;
      sq_err += r0 * r0 + r1 * r1;
    }
  }
  return sq_err;
}

// ---------------------------------------------------------------------------
// Device kernels. Device buffers are raw pointers allocated with omp_target_alloc.
// ---------------------------------------------------------------------------

// Sparse fused point & camera normal-equation assembly (eliminates Ucp, bcp, and reduce_cameras)
void run_build_points_and_cameras(const float* __restrict__ pose, const float* __restrict__ pts,
                                  const float* __restrict__ uobs, int C, int P, int K_vis,
                                  float lambda, float* __restrict__ U, float* __restrict__ bc,
                                  float* __restrict__ W, float* __restrict__ Vinv,
                                  float* __restrict__ Vdiag, float* __restrict__ bp) {
  constexpr int kCamAccum = 27;
  const int nteams = (P + kBlock - 1) / kBlock;
  const size_t nobs = static_cast<size_t>(P) * K_vis;
  #pragma omp target teams num_teams(nteams) thread_limit(kBlock) \
      is_device_ptr(pose, pts, uobs, U, bc, W, Vinv, Vdiag, bp)
  {
    float sh_cam[kCamAccum];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      const int p0 = omp_get_team_num() * kBlock;
      const int p1 = (p0 + kBlock - 1 < P) ? (p0 + kBlock - 1) : (P - 1);
      const int p = p0 + tid;
      const bool valid_p = (p < P);
      const int cs = valid_p ? cam_start(p, C, P, K_vis) : 0;
      const int c_min = cam_start(p0, C, P, K_vis);
      const int c_max = cam_start(p1, C, P, K_vis) + K_vis;

      float X[3] = {0.f, 0.f, 0.f};
      if (valid_p) {
        X[0] = pts[3 * p];
        X[1] = pts[3 * p + 1];
        X[2] = pts[3 * p + 2];
      }
      float V[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float g[3] = {0.f, 0.f, 0.f};

      for (int c = c_min; c < c_max; ++c) {
        if (tid < kCamAccum) sh_cam[tid] = 0.f;
        #pragma omp barrier

        if (valid_p && c >= cs && c < cs + K_vis) {
          const int k_obs = c - cs;
          const float* pc = pose + 12 * c;
          float u, v, Jc[12], Jp[6];
          const size_t wbase = static_cast<size_t>(c) * 18 * P + p;

          if (project_and_jacobians(pc, X, u, v, Jc, Jp)) {
            const size_t oi = static_cast<size_t>(k_obs) * P + p;
            const float r0 = uobs[oi] - u;
            const float r1 = uobs[nobs + oi] - v;
            const float w = d_student_loss(r0 * r0 + r1 * r1);
            const float wr0 = w * r0, wr1 = w * r1;

            int idx = 0;
            for (int i = 0; i < 6; ++i)
              for (int j = 0; j <= i; ++j) {
                const float val = w * (Jc[i] * Jc[j] + Jc[6 + i] * Jc[6 + j]);
                #pragma omp atomic update
                sh_cam[idx] += val;
                ++idx;
              }
            for (int i = 0; i < 6; ++i) {
              const float val = Jc[i] * wr0 + Jc[6 + i] * wr1;
              #pragma omp atomic update
              sh_cam[21 + i] += val;
            }
            for (int i = 0; i < 6; ++i)
              for (int k = 0; k < 3; ++k)
                W[wbase + static_cast<size_t>(i * 3 + k) * P] = w * (Jc[i] * Jp[k] + Jc[6 + i] * Jp[3 + k]);

            for (int a = 0; a < 3; ++a) {
              for (int b = 0; b < 3; ++b) V[a * 3 + b] += w * (Jp[a] * Jp[b] + Jp[3 + a] * Jp[3 + b]);
              g[a] += Jp[a] * wr0 + Jp[3 + a] * wr1;
            }
          } else {
            for (int i = 0; i < 18; ++i) W[wbase + static_cast<size_t>(i) * P] = 0.f;
          }
        }
        #pragma omp barrier

        if (tid < kCamAccum) {
          const float sum = sh_cam[tid];
          if (tid < 21) {
            int i = 0, rem = tid;
            while (rem > i) { rem -= (i + 1); ++i; }
            const int j = rem;
            #pragma omp atomic update
            U[c * 36 + i * 6 + j] += sum;
          } else {
            #pragma omp atomic update
            bc[c * 6 + (tid - 21)] += sum;
          }
        }
        #pragma omp barrier
      }

      if (valid_p) {
        for (int a = 0; a < 3; ++a) {
          Vdiag[3 * p + a] = V[a * 3 + a];
          V[a * 3 + a] *= (1.f + lambda);
        }
        inv3_ldlt(V, Vinv + 9 * p);
        for (int a = 0; a < 3; ++a) bp[3 * p + a] = g[a];
      }
    }
  }
}

// Sparse Y_cp = W_cp * V_p^{-1} (6x3) for active (c, p) pairs only.
void run_compute_y(const float* __restrict__ W, const float* __restrict__ Vinv, int C, int P,
                   int K_vis, float* __restrict__ Y) {
  const int total = P * K_vis;
  #pragma omp target teams distribute parallel for thread_limit(kBlock) \
      is_device_ptr(W, Vinv, Y)
  for (int idx = 0; idx < total; ++idx) {
    const int k_obs = idx / P, p = idx % P;
    const int c = cam_start(p, C, P, K_vis) + k_obs;
    const float* Vi = Vinv + 9 * p;
    float v[9];
    for (int k = 0; k < 9; ++k) v[k] = Vi[k];
    const size_t base = static_cast<size_t>(c) * 18 * P + p;
    const size_t stride = static_cast<size_t>(P);
    for (int i = 0; i < 6; ++i) {
      const size_t r = base + static_cast<size_t>(i * 3) * stride;
      const float w0 = W[r], w1 = W[r + stride], w2 = W[r + 2 * stride];
      Y[r]              = w0 * v[0] + w1 * v[3] + w2 * v[6];
      Y[r + stride]     = w0 * v[1] + w1 * v[4] + w2 * v[7];
      Y[r + 2 * stride] = w0 * v[2] + w1 * v[5] + w2 * v[8];
    }
  }
}

// Band-sparse lower-triangle reduced camera system S = blockdiag(U_damped) - Y * W^T (6C x 6C).
void run_build_schur(const float* __restrict__ U, const float* __restrict__ Y,
                     const float* __restrict__ W, int C, int P, int K_vis, float lambda,
                     float* __restrict__ S) {
  const int n = 6 * C;
  const int K = 3 * P;
  const int nt = (n + kSchurTile - 1) / kSchurTile;
  const int nblocks = nt * (nt + 1) / 2;
  #pragma omp target teams num_teams(nblocks) thread_limit(256) is_device_ptr(U, Y, W, S)
  {
    float As[kSchurTile][kSchurTile + 1];
    float Bs[kSchurTile][kSchurTile + 1];
    #pragma omp parallel num_threads(256)
    {
      const int b = omp_get_team_num();
      int bi = static_cast<int>((sqrtf(8.f * b + 1.f) - 1.f) * 0.5f);
      while ((bi + 1) * (bi + 2) / 2 <= b) ++bi;
      while (bi * (bi + 1) / 2 > b) --bi;
      const int bj = b - bi * (bi + 1) / 2;

      const int r0 = bi * kSchurTile;
      const int c0 = bj * kSchurTile;
      const int tid = omp_get_thread_num();
      const int ty = tid >> 4, tx = tid & 15;

      const int cam_r_min = r0 / 6;
      const int cam_c_max = ((c0 + kSchurTile - 1 < n - 1) ? (c0 + kSchurTile - 1) : (n - 1)) / 6;
      const bool in_band = (cam_r_min - cam_c_max) < K_vis;

      float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
      if (in_band) {
        for (int k0 = 0; k0 < K; k0 += kSchurTile) {
          if (r0 + kSchurTile <= n && k0 + kSchurTile <= K && (K & 3) == 0) {
            const int r = tid >> 3, k = (tid & 7) << 2;
            const Float4 ay =
                *reinterpret_cast<const Float4*>(Y + static_cast<size_t>(r0 + r) * K + k0 + k);
            const Float4 bw =
                *reinterpret_cast<const Float4*>(W + static_cast<size_t>(c0 + r) * K + k0 + k);
            As[r][k + 0] = ay.x; As[r][k + 1] = ay.y; As[r][k + 2] = ay.z; As[r][k + 3] = ay.w;
            Bs[r][k + 0] = bw.x; Bs[r][k + 1] = bw.y; Bs[r][k + 2] = bw.z; Bs[r][k + 3] = bw.w;
          } else {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int idx = tid + e * 256;
              const int r = idx >> 5, k = idx & 31;
              const int gr = r0 + r, gc = c0 + r, gk = k0 + k;
              As[r][k] = (gr < n && gk < K) ? Y[static_cast<size_t>(gr) * K + gk] : 0.f;
              Bs[r][k] = (gc < n && gk < K) ? W[static_cast<size_t>(gc) * K + gk] : 0.f;
            }
          }
          #pragma omp barrier
          #pragma unroll
          for (int k = 0; k < kSchurTile; ++k) {
            const float a0 = As[ty][k], a1 = As[ty + 16][k];
            const float b0 = Bs[tx][k], b1 = Bs[tx + 16][k];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
          }
          #pragma omp barrier
        }
      }

      const float acc[2][2] = {{acc00, acc01}, {acc10, acc11}};
      #pragma unroll
      for (int di = 0; di < 2; ++di) {
        const int row = r0 + ty + di * 16;
        if (row >= n) continue;
        const int c = row / 6, ir = row % 6;
        #pragma unroll
        for (int dj = 0; dj < 2; ++dj) {
          const int col = c0 + tx + dj * 16;
          if (col > row) continue;
          float val;
          if (row < 6 || col < 6) {
            val = (row == col) ? 1.f : 0.f;
          } else {
            const int c2 = col / 6, jc = col % 6;
            float u = (c == c2) ? U[c * 36 + ir * 6 + jc] : 0.f;
            if (row == col) u *= (1.f + lambda);
            val = u - acc[di][dj];
          }
          S[static_cast<size_t>(row) * n + col] = val;
        }
      }
    }
  }
}

// Reduced rhs: rhs_c = bc_c - sum_p Y_cp bp_p  (team-level parallel reduction over P)
void run_build_rhs(const float* __restrict__ bc, const float* __restrict__ Y,
                   const float* __restrict__ bp, int C, int P, float* __restrict__ rhs) {
  const int total = C * 6;
  #pragma omp target teams distribute num_teams(total) thread_limit(kBlock) \
      is_device_ptr(bc, Y, bp, rhs)
  for (int t = 0; t < total; ++t) {
    const int c = t / 6, i = t % 6;
    if (c == 0) {
      rhs[i] = 0.f;  // gauge: camera 0 is fixed
      continue;
    }
    const size_t stride = static_cast<size_t>(P);
    const float* Y0 = Y + static_cast<size_t>(c * 6 + i) * 3 * stride;
    const float* Y1 = Y0 + stride;
    const float* Y2 = Y1 + stride;
    float sum = 0.f;
    #pragma omp parallel for reduction(+:sum)
    for (int p = 0; p < P; ++p) {
      const float* b = bp + 3 * p;
      sum += Y0[p] * b[0] + Y1[p] * b[1] + Y2[p] * b[2];
    }
    rhs[6 * c + i] = bc[c * 6 + i] - sum;
  }
}

// ---------------------------------------------------------------------------
// Blocked right-looking Cholesky (lower, in place, row-major n x n) and the
// matching triangular solves. Team-scope arrays act as shared memory; power-of-
// two bit shifts (kTile == 32) avoid integer division inside the tile loops.
// ---------------------------------------------------------------------------

// Factor diagonal tile L_kk = chol(A_kk) in team-shared memory
void run_chol_diag(float* __restrict__ S, int n, int k0, int b, int* __restrict__ chol_fail) {
  #pragma omp target teams num_teams(1) thread_limit(kBlock) is_device_ptr(S, chol_fail)
  {
    float t[kTile][kTile + 1];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int i = e >> 5, j = e & 31;
        if (i < b && j <= i) t[i][j] = S[static_cast<size_t>(k0 + i) * n + k0 + j];
      }
      #pragma omp barrier
      for (int k = 0; k < b; ++k) {
        if (tid == 0) {
          const float v = t[k][k];
          if (!(v > 0.f) || !(v <= FLT_MAX)) {
            *chol_fail = 1;
            t[k][k] = 1.f;
          } else {
            t[k][k] = sqrtf(v);
          }
        }
        #pragma omp barrier
        const float d = t[k][k];
        for (int i = k + 1 + tid; i < b; i += kBlock) t[i][k] /= d;
        #pragma omp barrier
        for (int e = tid; e < kTile * kTile; e += kBlock) {
          const int i = e >> 5, j = e & 31;
          if (i > k && i < b && j > k && j <= i) t[i][j] -= t[i][k] * t[j][k];
        }
        #pragma omp barrier
      }
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int i = e >> 5, j = e & 31;
        if (i < b && j <= i) S[static_cast<size_t>(k0 + i) * n + k0 + j] = t[i][j];
      }
    }
  }
}

// Panel below the diagonal tile: L_ik = A_ik L_kk^{-T}, one thread per row i
void run_chol_panel(float* __restrict__ S, int n, int k0, int b) {
  const int m = n - k0 - b;
  const int groups = (m + kBlock - 1) / kBlock;
  #pragma omp target teams num_teams(groups) thread_limit(kBlock) is_device_ptr(S)
  {
    float L[kTile][kTile + 1];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int r = e >> 5, c = e & 31;
        if (r < b && c <= r) L[r][c] = S[static_cast<size_t>(k0 + r) * n + k0 + c];
      }
      #pragma omp barrier
      const int i = k0 + b + omp_get_team_num() * kBlock + tid;
      if (i < n) {
        float* row = S + static_cast<size_t>(i) * n + k0;
        float x[kTile];
        // run_chol_panel is only called when n - k0 - b > 0, so b == kTile always.
        #pragma unroll
        for (int j = 0; j < kTile; ++j) {
          float s = row[j];
          #pragma unroll
          for (int k = 0; k < j; ++k) s -= x[k] * L[j][k];
          x[j] = s / L[j][j];
        }
        #pragma unroll
        for (int j = 0; j < kTile; ++j) row[j] = x[j];
      }
    }
  }
}

// Trailing update A_ij -= L_ik L_jk for k in the block, lower triangle only.
// One team per 16x16 tile of (i, j); 256 threads per team.
void run_chol_update(float* __restrict__ S, int n, int k0, int b) {
  const int m = n - k0 - b;
  const int g = (m + 15) / 16;
  #pragma omp target teams num_teams(g * g) thread_limit(256) is_device_ptr(S)
  {
    float Ai[16][kTile + 1], Aj[16][kTile + 1];
    const int team = omp_get_team_num();
    const int ii = team / g, jj = team % g;  // row tile, column tile
    if (jj <= ii) {                          // strictly upper tiles are not stored
      #pragma omp parallel num_threads(256)
      {
        const int tid = omp_get_thread_num();
        const int ty = tid / 16, tx = tid % 16;
        const int r0 = k0 + b + ii * 16;
        const int c0 = k0 + b + jj * 16;
        for (int e = tid; e < 16 * kTile; e += 256) {
          const int r = e >> 5, k = e & 31;
          const int gi = r0 + r, gj = c0 + r;
          Ai[r][k] = (gi < n && k < b) ? S[static_cast<size_t>(gi) * n + k0 + k] : 0.f;
          Aj[r][k] = (gj < n && k < b) ? S[static_cast<size_t>(gj) * n + k0 + k] : 0.f;
        }
        #pragma omp barrier
        const int i = r0 + ty, j = c0 + tx;
        if (i < n && j <= i) {
          float s = 0.f;
          for (int k = 0; k < b; ++k) s += Ai[ty][k] * Aj[tx][k];
          S[static_cast<size_t>(i) * n + j] -= s;
        }
      }
    }
  }
}

// Forward solve inside the tile: y_i = (x_i - sum_{j<i} L_ij y_j) / L_ii.
// kBlock threads cooperatively load L into team-shared memory; thread 0 runs
// the 32-row sweep in shared memory (2 barriers total, avoiding warp-shuffle
// emulation and the 64 barriers of a column-oriented sweep).
void run_fwd_diag(const float* __restrict__ S, int n, int k0, int b, float* __restrict__ x) {
  #pragma omp target teams num_teams(1) thread_limit(kBlock) is_device_ptr(S, x)
  {
    float L[kTile][kTile + 1];
    float y[kTile];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int i = e >> 5, j = e & 31;
        if (i < b && j <= i) L[i][j] = S[static_cast<size_t>(k0 + i) * n + k0 + j];
      }
      if (tid < b) y[tid] = x[k0 + tid];
      #pragma omp barrier
      if (tid == 0) {
        for (int i = 0; i < b; ++i) {
          float p = 0.f;
          for (int j = 0; j < i; ++j) p += L[i][j] * y[j];
          y[i] = (y[i] - p) / L[i][i];
        }
      }
      #pragma omp barrier
      if (tid < b) x[k0 + tid] = y[tid];
    }
  }
}

// Backward solve inside the tile: x_i = (y_i - sum_{j>i} L_ji x_j) / L_ii.
void run_bwd_diag(const float* __restrict__ S, int n, int k0, int b, float* __restrict__ x) {
  #pragma omp target teams num_teams(1) thread_limit(kBlock) is_device_ptr(S, x)
  {
    float L[kTile][kTile + 1];
    float y[kTile];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int i = e >> 5, j = e & 31;
        if (i < b && j <= i) L[i][j] = S[static_cast<size_t>(k0 + i) * n + k0 + j];
      }
      if (tid < b) y[tid] = x[k0 + tid];
      #pragma omp barrier
      if (tid == 0) {
        for (int i = b - 1; i >= 0; --i) {
          float p = 0.f;
          for (int j = i + 1; j < b; ++j) p += L[j][i] * y[j];
          y[i] = (y[i] - p) / L[i][i];
        }
      }
      #pragma omp barrier
      if (tid < b) x[k0 + tid] = y[tid];
    }
  }
}

// Forward update of rows below the tile: x_i -= sum_j L_ij x_{k0+j}
void run_fwd_update(const float* __restrict__ S, int n, int k0, int b, float* __restrict__ x) {
  const int m = n - k0 - b;
  const int groups = (m + kBlock - 1) / kBlock;
  #pragma omp target teams num_teams(groups) thread_limit(kBlock) is_device_ptr(S, x)
  {
    float y[kTile];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      if (tid < b) y[tid] = x[k0 + tid];
      #pragma omp barrier
      const int i = k0 + b + omp_get_team_num() * kBlock + tid;
      if (i < n) {
        const float* row = S + static_cast<size_t>(i) * n + k0;
        float s = 0.f;
        for (int j = 0; j < b; ++j) s += row[j] * y[j];
        x[i] -= s;
      }
    }
  }
}

// Backward update of rows above the tile: x_i -= sum_j L_{k0+j, i} x_{k0+j}
void run_bwd_update(const float* __restrict__ S, int n, int k0, int b, float* __restrict__ x) {
  const int groups = (k0 + kBlock - 1) / kBlock;
  #pragma omp target teams num_teams(groups) thread_limit(kBlock) is_device_ptr(S, x)
  {
    float y[kTile];
    #pragma omp parallel num_threads(kBlock)
    {
      const int tid = omp_get_thread_num();
      if (tid < b) y[tid] = x[k0 + tid];
      #pragma omp barrier
      const int i = omp_get_team_num() * kBlock + tid;
      if (i < k0) {
        float s = 0.f;
        for (int j = 0; j < b; ++j) s += S[static_cast<size_t>(k0 + j) * n + i] * y[j];
        x[i] -= s;
      }
    }
  }
}

// Solve S x = rhs. S is overwritten by its Cholesky factor. Host-side launch sequence.
void cholesky_solve(int dev, float* S, const float* rhs, int n, float* x, int* d_chol_fail) {
  omp_target_memcpy(x, const_cast<float*>(rhs), sizeof(float) * n, 0, 0, dev, dev);
  const int nt = (n + kTile - 1) / kTile;
  for (int t = 0; t < nt; ++t) {
    const int k0 = t * kTile, b = std::min(kTile, n - k0);
    run_chol_diag(S, n, k0, b, d_chol_fail);
    if (n - k0 - b > 0) {
      run_chol_panel(S, n, k0, b);
      run_chol_update(S, n, k0, b);
    }
  }
  for (int t = 0; t < nt; ++t) {
    const int k0 = t * kTile, b = std::min(kTile, n - k0);
    run_fwd_diag(S, n, k0, b, x);
    if (n - k0 - b > 0) run_fwd_update(S, n, k0, b, x);
  }
  for (int t = nt - 1; t >= 0; --t) {
    const int k0 = t * kTile, b = std::min(kTile, n - k0);
    run_bwd_diag(S, n, k0, b, x);
    if (k0 > 0) run_bwd_update(S, n, k0, b, x);
  }
}

void run_zero_float(float* __restrict__ ptr, size_t count) {
  #pragma omp target teams distribute parallel for thread_limit(kBlock) is_device_ptr(ptr)
  for (size_t i = 0; i < count; ++i) ptr[i] = 0.f;
}

// Sparse back-substitution + point LM predicted reduction (cuVSLAM make_prediction)
float run_back_substitute(const float* __restrict__ W, const float* __restrict__ Vinv,
                          const float* __restrict__ Vdiag, const float* __restrict__ bp,
                          const float* __restrict__ dc, int C, int P, int K_vis, float lambda,
                          float* __restrict__ dp) {
  float pred = 0.f;
  #pragma omp target teams distribute parallel for thread_limit(kBlock) \
      is_device_ptr(W, Vinv, Vdiag, bp, dc, dp) reduction(+:pred)
  for (int p = 0; p < P; ++p) {
    const float g0 = bp[3 * p], g1 = bp[3 * p + 1], g2 = bp[3 * p + 2];
    float t[3] = {g0, g1, g2};
    const int cs = cam_start(p, C, P, K_vis);
    const size_t stride = static_cast<size_t>(P);
    for (int k_obs = 0; k_obs < K_vis; ++k_obs) {
      const int c = cs + k_obs;
      const size_t wbase = static_cast<size_t>(c) * 18 * P + p;
      for (int k = 0; k < 3; ++k) {
        float s = 0.f;
        for (int i = 0; i < 6; ++i)
          s += W[wbase + static_cast<size_t>(i * 3 + k) * stride] * dc[6 * c + i];
        t[k] -= s;
      }
    }
    const float* Vi = Vinv + 9 * p;
    const float d0 = Vi[0] * t[0] + Vi[1] * t[1] + Vi[2] * t[2];
    const float d1 = Vi[3] * t[0] + Vi[4] * t[1] + Vi[5] * t[2];
    const float d2 = Vi[6] * t[0] + Vi[7] * t[1] + Vi[8] * t[2];
    dp[3 * p + 0] = d0;
    dp[3 * p + 1] = d1;
    dp[3 * p + 2] = d2;
    pred += d0 * (g0 + lambda * Vdiag[3 * p + 0] * d0) +
            d1 * (g1 + lambda * Vdiag[3 * p + 1] * d1) +
            d2 * (g2 + lambda * Vdiag[3 * p + 2] * d2);
  }
  return pred;
}

// SE(3) exponential map update + camera LM predicted reduction (cuVSLAM sba_v1 + make_prediction)
float run_update_poses_se3(const float* __restrict__ pose_cur, const float* __restrict__ dc,
                           const float* __restrict__ U, const float* __restrict__ bc, int C,
                           float lambda, float* __restrict__ pose_try) {
  float pred = 0.f;
  #pragma omp target teams distribute parallel for thread_limit(kBlock) \
      is_device_ptr(pose_cur, dc, U, bc, pose_try) reduction(+:pred)
  for (int c = 0; c < C; ++c) {
    const float* tc = pose_cur + 12 * c;
    float* tt = pose_try + 12 * c;
    if (c == 0) {
      for (int i = 0; i < 12; ++i) tt[i] = tc[i];
      continue;
    }

    float local_pred = 0.f;
    for (int i = 0; i < 6; ++i) {
      const float d = dc[6 * c + i];
      local_pred += d * (bc[6 * c + i] + lambda * U[c * 36 + i * 6 + i] * d);
    }
    pred += local_pred;

    const float wx = dc[6 * c + 0], wy = dc[6 * c + 1], wz = dc[6 * c + 2];
    const float vx = dc[6 * c + 3], vy = dc[6 * c + 4], vz = dc[6 * c + 5];
    const float th2 = wx * wx + wy * wy + wz * wz;
    const float th = sqrtf(th2);

    float dR[9], dt[3];
    if (th < 1e-3f) {
      const float A = 1.f - th2 * (1.f / 6.f);
      const float B = 0.5f - th2 * (1.f / 24.f);
      const float C_t = (1.f / 6.f) - th2 * (1.f / 120.f);
      dR[0] = 1.f - B * (wy * wy + wz * wz); dR[1] = -A * wz + B * wx * wy;         dR[2] =  A * wy + B * wx * wz;
      dR[3] =  A * wz + B * wy * wx;         dR[4] = 1.f - B * (wx * wx + wz * wz); dR[5] = -A * wx + B * wy * wz;
      dR[6] = -A * wy + B * wz * wx;         dR[7] =  A * wx + B * wz * wy;         dR[8] = 1.f - B * (wx * wx + wy * wy);

      const float wxv_x = wy * vz - wz * vy;
      const float wxv_y = wz * vx - wx * vz;
      const float wxv_z = wx * vy - wy * vx;
      const float wxwxv_x = wy * wxv_z - wz * wxv_y;
      const float wxwxv_y = wz * wxv_x - wx * wxv_z;
      const float wxwxv_z = wx * wxv_y - wy * wxv_x;

      dt[0] = vx + B * wxv_x + C_t * wxwxv_x;
      dt[1] = vy + B * wxv_y + C_t * wxwxv_y;
      dt[2] = vz + B * wxv_z + C_t * wxwxv_z;
    } else {
      const float inv_th = 1.f / th;
      const float nx = wx * inv_th, ny = wy * inv_th, nz = wz * inv_th;
      const float co = cosf(th), si = sinf(th);
      const float omc = 1.f - co;
      const float s_th = si * inv_th;
      const float omc_th = omc * inv_th;

      dR[0] = co + omc * nx * nx;       dR[1] = omc * nx * ny - wz * s_th; dR[2] = omc * nx * nz + wy * s_th;
      dR[3] = omc * ny * nx + wz * s_th; dR[4] = co + omc * ny * ny;       dR[5] = omc * ny * nz - wx * s_th;
      dR[6] = omc * nz * nx - wy * s_th; dR[7] = omc * nz * ny + wx * s_th; dR[8] = co + omc * nz * nz;

      const float nxv_x = ny * vz - nz * vy;
      const float nxv_y = nz * vx - nx * vz;
      const float nxv_z = nx * vy - ny * vx;
      const float nxnxv_x = ny * nxv_z - nz * nxv_y;
      const float nxnxv_y = nz * nxv_x - nx * nxv_z;
      const float nxnxv_z = nx * nxv_y - ny * nxv_x;

      dt[0] = vx + omc_th * nxv_x + (1.f - s_th) * nxnxv_x;
      dt[1] = vy + omc_th * nxv_y + (1.f - s_th) * nxnxv_y;
      dt[2] = vz + omc_th * nxv_z + (1.f - s_th) * nxnxv_z;
    }

    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        tt[i * 3 + j] = dR[i * 3 + 0] * tc[0 * 3 + j] +
                        dR[i * 3 + 1] * tc[1 * 3 + j] +
                        dR[i * 3 + 2] * tc[2 * 3 + j];
      }
      tt[9 + i] = dR[i * 3 + 0] * tc[9] + dR[i * 3 + 1] * tc[10] + dR[i * 3 + 2] * tc[11] + dt[i];
    }
  }
  return pred;
}

void run_update_points(const float* __restrict__ pts_cur, const float* __restrict__ dp, int npts,
                       float* __restrict__ pts_try) {
  #pragma omp target teams distribute parallel for thread_limit(kBlock) \
      is_device_ptr(pts_cur, dp, pts_try)
  for (int q = 0; q < npts; ++q) {
    pts_try[q] = pts_cur[q] + dp[q];
  }
}

// Sparse GPU-side reduction of Student-t robust cost, squared reprojection error, and near-plane skips
CostStats run_compute_cost(int dev, int host, const float* __restrict__ pose,
                           const float* __restrict__ pts, const float* __restrict__ uobs, int C,
                           int P, int K_vis, const int* __restrict__ d_chol_fail) {
  float rob = 0.f;
  float sq = 0.f;
  int skip = 0;
  int chol_fail = 0;
  const size_t nobs = static_cast<size_t>(P) * K_vis;
  #pragma omp target teams distribute parallel for thread_limit(kBlock) \
      is_device_ptr(pose, pts, uobs) reduction(+:rob, sq, skip)
  for (int p = 0; p < P; ++p) {
    const float X[3] = {pts[3 * p], pts[3 * p + 1], pts[3 * p + 2]};
    const int cs = cam_start(p, C, P, K_vis);
    float s_rob = 0.f;
    float s_sq = 0.f;
    int n_skip = 0;
    for (int k_obs = 0; k_obs < K_vis; ++k_obs) {
      const int c = cs + k_obs;
      float xc, yc, zc;
      transform_point(pose + 12 * c, X, xc, yc, zc);
      if (zc > kNearPlane) {
        const float iz = 1.f / zc;
        const float u = kFocal * xc * iz + kCx;
        const float v = kFocal * yc * iz + kCy;
        const size_t oi = static_cast<size_t>(k_obs) * P + p;
        const float r0 = uobs[oi] - u;
        const float r1 = uobs[nobs + oi] - v;
        const float r2 = r0 * r0 + r1 * r1;
        s_rob += student_loss(r2);
        s_sq += r2;
      } else {
        ++n_skip;
      }
    }
    rob += s_rob;
    sq += s_sq;
    skip += n_skip;
  }
  if (d_chol_fail) {
    omp_target_memcpy(&chol_fail, const_cast<int*>(d_chol_fail), sizeof(int), 0, 0, host, dev);
  }
  return {rob, sq, 0.f, skip, chol_fail};
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: %s <num cameras> <num points> <repeat>\n", argv[0]);
    return 1;
  }

  const int C = atoi(argv[1]);
  const int P = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  if (C < 2 || P < 4 || repeat <= 0) {
    fprintf(stderr, "Invalid arguments: cameras >= 2, points >= 4, repeat > 0 required.\n");
    return 1;
  }

  const int dev = omp_get_default_device();
  const int host = omp_get_initial_device();
  if (omp_get_num_devices() == 0) {
    fprintf(stderr, "No OpenMP offload device found.\n");
    return 1;
  }

  const int n = 6 * C;
  const int K_vis = std::min(C, kMaxVisCams);
  const size_t nobs = static_cast<size_t>(P) * K_vis;
  const size_t wy_elems = static_cast<size_t>(C) * 18 * P;

  // Synthetic scene: ground truth, noise-free sparse observations, perturbed initial guess
  std::mt19937 gen(123);
  std::uniform_real_distribution<float> rot(-0.1f, 0.1f);
  std::uniform_real_distribution<float> tr(-0.5f, 0.5f);
  std::uniform_real_distribution<float> tz(-0.2f, 0.2f);
  std::uniform_real_distribution<float> px(-2.f, 2.f);
  std::uniform_real_distribution<float> pz(4.f, 8.f);
  std::uniform_real_distribution<float> nrot(-0.02f, 0.02f);
  std::uniform_real_distribution<float> ntr(-0.05f, 0.05f);
  std::uniform_real_distribution<float> npt(-0.1f, 0.1f);

  std::vector<float> pose_gt(12 * C), pose_init(12 * C);
  std::vector<float> pts_gt(3 * P), pts_init(3 * P);
  std::vector<float> uobs(2 * nobs);
  for (int c = 0; c < C; ++c) {
    float cgt[6], cinit[6];
    for (int i = 0; i < 3; ++i) cgt[i] = rot(gen);
    cgt[3] = tr(gen);
    cgt[4] = tr(gen);
    cgt[5] = tz(gen);
    for (int i = 0; i < 6; ++i)
      cinit[i] = cgt[i] + ((i < 3) ? nrot(gen) : ntr(gen));
    host_rot_matrix(cgt, &pose_gt[12 * c]);
    pose_gt[12 * c + 9] = cgt[3];
    pose_gt[12 * c + 10] = cgt[4];
    pose_gt[12 * c + 11] = cgt[5];
    host_rot_matrix(cinit, &pose_init[12 * c]);
    pose_init[12 * c + 9] = cinit[3];
    pose_init[12 * c + 10] = cinit[4];
    pose_init[12 * c + 11] = cinit[5];
  }
  for (int p = 0; p < P; ++p) {
    pts_gt[3 * p] = px(gen);
    pts_gt[3 * p + 1] = px(gen);
    pts_gt[3 * p + 2] = pz(gen);
    for (int i = 0; i < 3; ++i) pts_init[3 * p + i] = pts_gt[3 * p + i] + npt(gen);
  }
  for (int p = 0; p < P; ++p) {
    const int cs = cam_start(p, C, P, K_vis);
    for (int k_obs = 0; k_obs < K_vis; ++k_obs) {
      const int c = cs + k_obs;
      float u, v;
      host_project(&pose_gt[12 * c], &pts_gt[3 * p], u, v);
      const size_t oi = static_cast<size_t>(k_obs) * P + p;
      uobs[oi] = u;
      uobs[nobs + oi] = v;
    }
  }

  // Device buffers
  auto dalloc = [&](size_t count) {
    float* p = static_cast<float*>(omp_target_alloc(sizeof(float) * count, dev));
    if (!p) {
      fprintf(stderr, "omp_target_alloc failed\n");
      exit(EXIT_FAILURE);
    }
    return p;
  };
  auto h2d = [&](float* d, const float* h, size_t count) {
    omp_target_memcpy(d, const_cast<float*>(h), sizeof(float) * count, 0, 0, dev, host);
  };

  float* d_pose_a = dalloc(12 * C);
  float* d_pose_b = dalloc(12 * C);
  float* d_pts_a = dalloc(3 * P);
  float* d_pts_b = dalloc(3 * P);
  float* d_uobs = dalloc(2 * nobs);
  float* d_W = dalloc(wy_elems);
  float* d_Y = dalloc(wy_elems);
  float* d_Vinv = dalloc(9 * P);
  float* d_Vdiag = dalloc(3 * P);
  float* d_bp = dalloc(3 * P);
  float* d_U = dalloc(36 * C);
  float* d_bc = dalloc(6 * C);
  float* d_S = dalloc(static_cast<size_t>(n) * n);
  float* d_rhs = dalloc(n);
  float* d_dc = dalloc(n);
  float* d_dp = dalloc(3 * P);
  int* d_chol_fail = static_cast<int*>(omp_target_alloc(sizeof(int), dev));
  if (!d_chol_fail) {
    fprintf(stderr, "omp_target_alloc failed\n");
    exit(EXIT_FAILURE);
  }
  h2d(d_uobs, uobs.data(), 2 * nobs);
  run_zero_float(d_W, wy_elems);
  run_zero_float(d_Y, wy_elems);

  double total_us = 0.0;
  size_t total_iters = 0;
  double init_sq_err = 0.0, final_sq_err = 0.0;
  const double pass_sq_thresh = static_cast<double>(kPassRmse) * kPassRmse * 2.0 * nobs;

  for (int rep = -1; rep < repeat; ++rep) {  // rep == -1 is a warmup solve
    float *pose = d_pose_a, *pts = d_pts_a;
    float *pose_t = d_pose_b, *pts_t = d_pts_b;
    h2d(pose, pose_init.data(), 12 * C);
    h2d(pts, pts_init.data(), 3 * P);

    CostStats cur = run_compute_cost(dev, host, pose, pts, d_uobs, C, P, K_vis, nullptr);
    if (rep == 0) init_sq_err = cur.sq_err;
    float lambda = kLambda0;
    float nu = 2.f;
    const int zero = 0;
    int iters_done = 0;

    auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < kMaxLmIters; ++it) {
      ++iters_done;
      omp_target_memcpy(d_chol_fail, const_cast<int*>(&zero), sizeof(int), 0, 0, dev, host);
      run_zero_float(d_U, 36 * C);
      run_zero_float(d_bc, 6 * C);
      run_build_points_and_cameras(pose, pts, d_uobs, C, P, K_vis, lambda, d_U, d_bc, d_W, d_Vinv,
                                   d_Vdiag, d_bp);
      run_compute_y(d_W, d_Vinv, C, P, K_vis, d_Y);
      run_build_schur(d_U, d_Y, d_W, C, P, K_vis, lambda, d_S);
      run_build_rhs(d_bc, d_Y, d_bp, C, P, d_rhs);
      cholesky_solve(dev, d_S, d_rhs, n, d_dc, d_chol_fail);
      const float pred_pts =
          run_back_substitute(d_W, d_Vinv, d_Vdiag, d_bp, d_dc, C, P, K_vis, lambda, d_dp);
      const float pred_cam = run_update_poses_se3(pose, d_dc, d_U, d_bc, C, lambda, pose_t);
      run_update_points(pts, d_dp, 3 * P, pts_t);
      CostStats tried = run_compute_cost(dev, host, pose_t, pts_t, d_uobs, C, P, K_vis, d_chol_fail);
      tried.pred_reduction = pred_pts + pred_cam;
      const float actual_red = cur.robust_cost - tried.robust_cost;
      if (tried.chol_fail == 0 && tried.num_skipped == 0 && actual_red > 0.f) {
        const float rel_change = actual_red / std::max(cur.robust_cost, 1e-12f);
        std::swap(pose, pose_t);
        std::swap(pts, pts_t);
        cur = tried;
        if (tried.pred_reduction > 0.f) {
          const float rho = std::min(actual_red / tried.pred_reduction, 1e3f);
          const float t = 2.f * rho - 1.f;
          const float factor = std::max(1.f / 3.f, 1.f - t * t * t);
          lambda = std::max(lambda * factor, 1e-12f);
        } else {
          lambda = std::max(lambda * (1.f / 3.f), 1e-12f);
        }
        nu = 2.f;
        if (rel_change < kRelTol && cur.sq_err < pass_sq_thresh) break;
      } else {
        lambda = std::min(lambda * nu, 1e8f);
        nu = std::min(nu * 2.f, 1e6f);
      }
    }
    auto end = std::chrono::steady_clock::now();

    if (rep >= 0) {
      total_us += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1e-3;
      total_iters += iters_done;
    }
    if (rep == repeat - 1) {
      std::vector<float> pose_opt(12 * C), pts_opt(3 * P);
      omp_target_memcpy(pose_opt.data(), pose, sizeof(float) * 12 * C, 0, 0, host, dev);
      omp_target_memcpy(pts_opt.data(), pts, sizeof(float) * 3 * P, 0, 0, host, dev);
      final_sq_err = host_sq_err(pose_opt, pts_opt, uobs, C, P, K_vis);
    }
  }

  const double avg_us = total_us / static_cast<double>(total_iters);
  const double init_rmse = std::sqrt(init_sq_err / (2.0 * nobs));
  const double final_rmse = std::sqrt(final_sq_err / (2.0 * nobs));

  printf("Problem: %d cameras, %d points, %zu observations\n", C, P, nobs);
  printf("Average LM iteration time: %.3f (us)\n", avg_us);
  printf("Initial reprojection RMSE: %.4f px\n", init_rmse);
  printf("Final reprojection RMSE: %e px -> %s\n", final_rmse,
         (final_rmse < kPassRmse) ? "PASS" : "FAIL");

  for (float* p : {d_pose_a, d_pose_b, d_pts_a, d_pts_b, d_uobs, d_W, d_Y, d_Vinv, d_Vdiag,
                   d_bp, d_U, d_bc, d_S, d_rhs, d_dc, d_dp})
    omp_target_free(p, dev);
  omp_target_free(d_chol_fail, dev);

  return (final_rmse < kPassRmse) ? 0 : 1;
}
