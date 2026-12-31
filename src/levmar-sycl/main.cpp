#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace {

// Pinhole camera with fixed intrinsics
constexpr float kFocal = 500.f;
constexpr float kCx = 320.f;
constexpr float kCy = 240.f;

constexpr int kBlock = 256;         // work-group size for all kernels
constexpr int kTile = 32;           // block size of the blocked Cholesky
constexpr int kSchurTile = 32;      // output & K tile size for tiled build_schur SGEMM
constexpr int kMaxLmIters = 20;      // max Levenberg-Marquardt iterations per solve
constexpr int kMaxVisCams = 12;      // sparse co-visibility window size (cameras per point)
constexpr float kLambda0 = 1e-3f;    // initial damping
constexpr float kPassRmse = 1e-2f;   // final reprojection RMSE (px) to pass
constexpr float kNearPlane = 1e-3f;  // cuVSLAM near-plane depth guard (IsDepthInFront)
constexpr float kRobustDelta = 25.f; // Student-t robustifier scale (px^2)
constexpr float kRelTol = 1e-6f;     // cuVSLAM relative cost convergence threshold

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
  return (kRobustDelta + 1.f) * sycl::log1p(r_sq / kRobustDelta);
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
  const float d0 = sycl::fabs(a00), d1 = sycl::fabs(a11), d2 = sycl::fabs(a22);
  if (sycl::fmax(d1, d2) > d0) {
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

  const float max_diag = sycl::fmax(sycl::fabs(a00), sycl::fmax(sycl::fabs(a11), sycl::fabs(a22)));
  const float eps = 1e-12f * max_diag;

  a00 = sycl::fmax(a00, 0.f);
  const float l10 = (a00 > eps) ? (a10 / a00) : 0.f;
  const float l20 = (a00 > eps) ? (a20 / a00) : 0.f;

  float s11 = a11 - l10 * l10 * a00;
  float s22 = a22 - l20 * l20 * a00;
  float u10 = l10, u20 = l20;
  if (sycl::fabs(s22) > sycl::fabs(s11)) {
    swap_f(u10, u20);
    swap_f(s11, s22);
    p12 = true;
  }

  const float dd1 = sycl::fmax(s11, 0.f);
  const float l21 = (dd1 > eps) ? ((a21 - u20 * u10 * a00) / dd1) : 0.f;
  const float dd2 = sycl::fmax(s22 - l21 * l21 * dd1, 0.f);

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

}  // namespace

// ---------------------------------------------------------------------------
// Kernels: one work-item per point / camera / (camera, entry) / (camera, camera, entry)
// ---------------------------------------------------------------------------

// Sparse fused point & camera normal-equation assembly (eliminates Ucp, bcp, and reduce_cameras)
void submit_build_points_and_cameras(sycl::queue& q, const float* pose, const float* pts,
                                     const float* uobs, int C, int P, int K_vis, float lambda,
                                     float* U, float* bc, float* W, float* Vinv, float* Vdiag,
                                     float* bp) {
  constexpr int kCamAccum = 27;
  constexpr int kMaxSubGroups = kBlock / 4;  // supports sub-group sizes >= 4
  const int groups = (P + kBlock - 1) / kBlock;
  const size_t nobs = static_cast<size_t>(P) * K_vis;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> sh_cam({kMaxSubGroups, kCamAccum + 1}, cgh);
    cgh.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const auto sg = item.get_sub_group();
      const int tid = static_cast<int>(item.get_local_id(0));
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int wid = static_cast<int>(sg.get_group_linear_id());
      const int nsg = static_cast<int>(sg.get_group_linear_range());
      const int p0 = static_cast<int>(group.get_group_id(0)) * kBlock;
      const int p1 = sycl::min(P - 1, p0 + kBlock - 1);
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
        float acc[kCamAccum];
        #pragma unroll
        for (int e = 0; e < kCamAccum; ++e) acc[e] = 0.f;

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
            #pragma unroll
            for (int i = 0; i < 6; ++i)
              for (int j = 0; j <= i; ++j)
                acc[idx++] = w * (Jc[i] * Jc[j] + Jc[6 + i] * Jc[6 + j]);
            #pragma unroll
            for (int i = 0; i < 6; ++i)
              acc[21 + i] = Jc[i] * wr0 + Jc[6 + i] * wr1;

            #pragma unroll
            for (int i = 0; i < 6; ++i)
              for (int k = 0; k < 3; ++k)
                W[wbase + static_cast<size_t>(i * 3 + k) * P] = w * (Jc[i] * Jp[k] + Jc[6 + i] * Jp[3 + k]);

            #pragma unroll
            for (int a = 0; a < 3; ++a) {
              for (int b = 0; b < 3; ++b) V[a * 3 + b] += w * (Jp[a] * Jp[b] + Jp[3 + a] * Jp[3 + b]);
              g[a] += Jp[a] * wr0 + Jp[3 + a] * wr1;
            }
          } else {
            #pragma unroll
            for (int i = 0; i < 18; ++i) W[wbase + static_cast<size_t>(i) * P] = 0.f;
          }
        }

        // Sub-group reduction + single shared-memory reduction per camera c
        #pragma unroll
        for (int e = 0; e < kCamAccum; ++e) {
          const float val = sycl::reduce_over_group(sg, acc[e], sycl::plus<float>());
          if (lane == 0) sh_cam[wid][e] = val;
        }
        sycl::group_barrier(group);

        if (tid < kCamAccum) {
          float sum = 0.f;
          for (int w_i = 0; w_i < nsg; ++w_i) sum += sh_cam[w_i][tid];
          if (tid < 21) {
            int i = 0, rem = tid;
            while (rem > i) { rem -= (i + 1); ++i; }
            const int j = rem;
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(U[c * 36 + i * 6 + j])
                .fetch_add(sum);
          } else {
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(bc[c * 6 + (tid - 21)])
                .fetch_add(sum);
          }
        }
        sycl::group_barrier(group);
      }

      if (!valid_p) return;
      for (int a = 0; a < 3; ++a) {
        Vdiag[3 * p + a] = V[a * 3 + a];
        V[a * 3 + a] *= (1.f + lambda);
      }
      inv3_ldlt(V, Vinv + 9 * p);
      for (int a = 0; a < 3; ++a) bp[3 * p + a] = g[a];
    });
  });
}

// Sparse Y_cp = W_cp * V_p^{-1} (6x3) for active (c, p) pairs only.
void submit_compute_y(sycl::queue& q, const float* W, const float* Vinv, int C, int P, int K_vis,
                      float* Y) {
  const int total = P * K_vis;
  const int groups = (total + kBlock - 1) / kBlock;
  q.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
    const int idx = item.get_global_id(0);
    if (idx >= total) return;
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
  });
}

// Band-sparse lower-triangle reduced camera system S = blockdiag(U_damped) - Y * W^T (6C x 6C).
void submit_build_schur(sycl::queue& q, const float* U, const float* Y, const float* W, int C,
                        int P, int K_vis, float lambda, float* S) {
  const int n = 6 * C;
  const int K = 3 * P;
  const int nt = (n + kSchurTile - 1) / kSchurTile;
  const int nblocks = nt * (nt + 1) / 2;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> As({kSchurTile, kSchurTile + 1}, cgh);
    sycl::local_accessor<float, 2> Bs({kSchurTile, kSchurTile + 1}, cgh);
    cgh.parallel_for(sycl::nd_range<1>(nblocks * 256, 256), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int b = static_cast<int>(group.get_group_id(0));
      int bi = static_cast<int>((sycl::sqrt(8.f * b + 1.f) - 1.f) * 0.5f);
      while ((bi + 1) * (bi + 2) / 2 <= b) ++bi;
      while (bi * (bi + 1) / 2 > b) --bi;
      const int bj = b - bi * (bi + 1) / 2;
      if (bi >= nt) return;

      const int r0 = bi * kSchurTile;
      const int c0 = bj * kSchurTile;
      const int tid = static_cast<int>(item.get_local_id(0));
      const int ty = tid >> 4, tx = tid & 15;

      const int cam_r_min = r0 / 6;
      const int cam_c_max = sycl::min(n - 1, c0 + kSchurTile - 1) / 6;
      const bool in_band = (cam_r_min - cam_c_max) < K_vis;

      float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
      if (in_band) {
        for (int k0 = 0; k0 < K; k0 += kSchurTile) {
          if (r0 + kSchurTile <= n && k0 + kSchurTile <= K && (K & 3) == 0) {
            const int r = tid >> 3, k = (tid & 7) << 2;
            const sycl::float4 ay =
                *reinterpret_cast<const sycl::float4*>(Y + static_cast<size_t>(r0 + r) * K + k0 + k);
            const sycl::float4 bw =
                *reinterpret_cast<const sycl::float4*>(W + static_cast<size_t>(c0 + r) * K + k0 + k);
            As[r][k + 0] = ay.x(); As[r][k + 1] = ay.y(); As[r][k + 2] = ay.z(); As[r][k + 3] = ay.w();
            Bs[r][k + 0] = bw.x(); Bs[r][k + 1] = bw.y(); Bs[r][k + 2] = bw.z(); Bs[r][k + 3] = bw.w();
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
          sycl::group_barrier(group);
          #pragma unroll
          for (int k = 0; k < kSchurTile; ++k) {
            const float a0 = As[ty][k], a1 = As[ty + 16][k];
            const float b0 = Bs[tx][k], b1 = Bs[tx + 16][k];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
          }
          sycl::group_barrier(group);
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
    });
  });
}

// Reduced rhs: rhs_c = bc_c - sum_p Y_cp bp_p. One work-group per (camera, row).
void submit_build_rhs(sycl::queue& q, const float* bc, const float* Y, const float* bp, int C,
                      int P, float* rhs) {
  const int total = C * 6;
  q.parallel_for(sycl::nd_range<1>(total * kBlock, kBlock), [=](sycl::nd_item<1> item) {
    const int g = static_cast<int>(item.get_group(0));
    const int c = g / 6, i = g % 6;
    float sum = 0.f;
    if (c != 0) {  // gauge: camera 0 is fixed, so its rhs is zero and needs no reduction
      const size_t stride = static_cast<size_t>(P);
      const float* Y0 = Y + static_cast<size_t>(c * 6 + i) * 3 * stride;
      const float* Y1 = Y0 + stride;
      const float* Y2 = Y1 + stride;
      for (int p = item.get_local_id(0); p < P; p += kBlock) {
        const float* b = bp + 3 * p;
        sum += Y0[p] * b[0] + Y1[p] * b[1] + Y2[p] * b[2];
      }
    }
    sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
    if (item.get_local_id(0) == 0) rhs[6 * c + i] = (c == 0) ? 0.f : bc[c * 6 + i] - sum;
  });
}

// ---------------------------------------------------------------------------
// Blocked right-looking Cholesky (lower, in place, row-major n x n) and the
// matching triangular solves. Each block column of width kTile is processed by
// a short sequence of kernels: factor the diagonal tile, solve the panel below
// it, update the trailing matrix, then forward/backward tile steps for the solves.
// ---------------------------------------------------------------------------

// Factor diagonal tile L_kk = chol(A_kk) in local memory
void submit_chol_diag(sycl::queue& q, float* S, int n, int k0, int b, int* chol_fail) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> t({kTile, kTile + 1}, cgh);
    cgh.parallel_for(sycl::nd_range<1>(kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int tid = item.get_local_id(0);
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int i = e >> 5, j = e & 31;
        if (i < b && j <= i) t[i][j] = S[static_cast<size_t>(k0 + i) * n + k0 + j];
      }
      sycl::group_barrier(group);
      for (int k = 0; k < b; ++k) {
        if (tid == 0) {
          const float v = t[k][k];
          if (!(v > 0.f) || !sycl::isfinite(v)) {
            *chol_fail = 1;
            t[k][k] = 1.f;
          } else {
            t[k][k] = sycl::sqrt(v);
          }
        }
        sycl::group_barrier(group);
        const float d = t[k][k];
        for (int i = k + 1 + tid; i < b; i += kBlock) t[i][k] /= d;
        sycl::group_barrier(group);
        for (int e = tid; e < kTile * kTile; e += kBlock) {
          const int i = e >> 5, j = e & 31;
          if (i > k && i < b && j > k && j <= i) t[i][j] -= t[i][k] * t[j][k];
        }
        sycl::group_barrier(group);
      }
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int i = e >> 5, j = e & 31;
        if (i < b && j <= i) S[static_cast<size_t>(k0 + i) * n + k0 + j] = t[i][j];
      }
    });
  });
}

// Panel below the diagonal tile: L_ik = A_ik L_kk^{-T}, one work-item per row i
void submit_chol_panel(sycl::queue& q, float* S, int n, int k0, int b) {
  const int m = n - k0 - b;
  const int groups = (m + kBlock - 1) / kBlock;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> L({kTile, kTile + 1}, cgh);
    cgh.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int tid = item.get_local_id(0);
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int r = e >> 5, c = e & 31;
        if (r < b && c <= r) L[r][c] = S[static_cast<size_t>(k0 + r) * n + k0 + c];
      }
      sycl::group_barrier(group);
      const int i = k0 + b + static_cast<int>(item.get_global_id(0));
      if (i >= n) return;
      float* row = S + static_cast<size_t>(i) * n + k0;
      float x[kTile];
      // chol_panel is only called when m = n - k0 - b > 0, so b == kTile always.
      #pragma unroll
      for (int j = 0; j < kTile; ++j) {
        float s = row[j];
        #pragma unroll
        for (int k = 0; k < j; ++k) s -= x[k] * L[j][k];
        x[j] = s / L[j][j];
      }
      #pragma unroll
      for (int j = 0; j < kTile; ++j) row[j] = x[j];
    });
  });
}

// Trailing update A_ij -= L_ik L_jk for k in the block, lower triangle only.
// 16x16 work-items per group; each group covers a 16x16 tile of (i, j).
void submit_chol_update(sycl::queue& q, float* S, int n, int k0, int b) {
  const int m = n - k0 - b;
  const int g = (m + 15) / 16;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> Ai({16, kTile + 1}, cgh);
    sycl::local_accessor<float, 2> Aj({16, kTile + 1}, cgh);
    cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(g * 16, g * 16), sycl::range<2>(16, 16)),
                     [=](sycl::nd_item<2> item) {
      const auto group = item.get_group();
      const int ii = static_cast<int>(group.get_group_id(0));  // row tile
      const int jj = static_cast<int>(group.get_group_id(1));  // column tile
      if (jj > ii) return;  // strictly upper tiles are not stored (uniform per group)
      const int ty = item.get_local_id(0), tx = item.get_local_id(1);
      const int tid = ty * 16 + tx;
      const int r0 = k0 + b + ii * 16;
      const int c0 = k0 + b + jj * 16;
      for (int e = tid; e < 16 * kTile; e += 256) {
        const int r = e >> 5, k = e & 31;
        const int gi = r0 + r, gj = c0 + r;
        Ai[r][k] = (gi < n && k < b) ? S[static_cast<size_t>(gi) * n + k0 + k] : 0.f;
        Aj[r][k] = (gj < n && k < b) ? S[static_cast<size_t>(gj) * n + k0 + k] : 0.f;
      }
      sycl::group_barrier(group);
      const int i = r0 + ty, j = c0 + tx;
      if (i < n && j <= i) {
        float s = 0.f;
        for (int k = 0; k < b; ++k) s += Ai[ty][k] * Aj[tx][k];
        S[static_cast<size_t>(i) * n + j] -= s;
      }
    });
  });
}

// Forward solve inside the tile: y_i = (x_i - sum_{j<i} L_ij y_j) / L_ii.
// The first sub-group runs the sequential sweep; each row's dot product is a
// sub-group reduction, so the code is independent of the sub-group size.
void submit_fwd_diag(sycl::queue& q, const float* S, int n, int k0, int b, float* x) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> L({kTile, kTile + 1}, cgh);
    sycl::local_accessor<float, 1> y(kTile, cgh);
    cgh.parallel_for(sycl::nd_range<1>(kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int tid = item.get_local_id(0);
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int r = e >> 5, c = e & 31;
        if (r < b && c <= r) L[r][c] = S[static_cast<size_t>(k0 + r) * n + k0 + c];
      }
      if (tid < b) y[tid] = x[k0 + tid];
      sycl::group_barrier(group);
      const auto sg = item.get_sub_group();
      if (sg.get_group_linear_id() == 0) {
        const int lane = sg.get_local_linear_id();
        const int w = sg.get_local_linear_range();
        for (int i = 0; i < b; ++i) {
          float p = 0.f;
          for (int j = lane; j < i; j += w) p += L[i][j] * y[j];
          p = sycl::reduce_over_group(sg, p, sycl::plus<float>());
          if (lane == 0) y[i] = (y[i] - p) / L[i][i];
          sycl::group_barrier(sg);
        }
      }
      sycl::group_barrier(group);
      if (tid < b) x[k0 + tid] = y[tid];
    });
  });
}

// Backward solve inside the tile: x_i = (y_i - sum_{j>i} L_ji x_j) / L_ii
void submit_bwd_diag(sycl::queue& q, const float* S, int n, int k0, int b, float* x) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> L({kTile, kTile + 1}, cgh);
    sycl::local_accessor<float, 1> y(kTile, cgh);
    cgh.parallel_for(sycl::nd_range<1>(kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int tid = item.get_local_id(0);
      for (int e = tid; e < kTile * kTile; e += kBlock) {
        const int r = e >> 5, c = e & 31;
        if (r < b && c <= r) L[r][c] = S[static_cast<size_t>(k0 + r) * n + k0 + c];
      }
      if (tid < b) y[tid] = x[k0 + tid];
      sycl::group_barrier(group);
      const auto sg = item.get_sub_group();
      if (sg.get_group_linear_id() == 0) {
        const int lane = sg.get_local_linear_id();
        const int w = sg.get_local_linear_range();
        for (int i = b - 1; i >= 0; --i) {
          float p = 0.f;
          for (int j = i + 1 + lane; j < b; j += w) p += L[j][i] * y[j];
          p = sycl::reduce_over_group(sg, p, sycl::plus<float>());
          if (lane == 0) y[i] = (y[i] - p) / L[i][i];
          sycl::group_barrier(sg);
        }
      }
      sycl::group_barrier(group);
      if (tid < b) x[k0 + tid] = y[tid];
    });
  });
}

// Forward update of rows below the tile: x_i -= sum_j L_ij x_{k0+j}
void submit_fwd_update(sycl::queue& q, const float* S, int n, int k0, int b, float* x) {
  const int m = n - k0 - b;
  const int groups = (m + kBlock - 1) / kBlock;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> y(kTile, cgh);
    cgh.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int tid = item.get_local_id(0);
      if (tid < b) y[tid] = x[k0 + tid];
      sycl::group_barrier(group);
      const int i = k0 + b + static_cast<int>(item.get_global_id(0));
      if (i >= n) return;
      const float* row = S + static_cast<size_t>(i) * n + k0;
      float s = 0.f;
      for (int j = 0; j < b; ++j) s += row[j] * y[j];
      x[i] -= s;
    });
  });
}

// Backward update of rows above the tile: x_i -= sum_j L_{k0+j, i} x_{k0+j}
void submit_bwd_update(sycl::queue& q, const float* S, int n, int k0, int b, float* x) {
  const int groups = (k0 + kBlock - 1) / kBlock;
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> y(kTile, cgh);
    cgh.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const int tid = item.get_local_id(0);
      if (tid < b) y[tid] = x[k0 + tid];
      sycl::group_barrier(group);
      const int i = static_cast<int>(item.get_global_id(0));
      if (i >= k0) return;
      float s = 0.f;
      for (int j = 0; j < b; ++j) s += S[static_cast<size_t>(k0 + j) * n + i] * y[j];
      x[i] -= s;
    });
  });
}

// Solve S x = rhs. S is overwritten by its Cholesky factor.
void cholesky_solve(sycl::queue& q, float* S, const float* rhs, int n, float* x, int* d_chol_fail) {
  q.memcpy(x, rhs, sizeof(float) * n);
  const int nt = (n + kTile - 1) / kTile;
  for (int t = 0; t < nt; ++t) {
    const int k0 = t * kTile, b = std::min(kTile, n - k0);
    submit_chol_diag(q, S, n, k0, b, d_chol_fail);
    if (n - k0 - b > 0) {
      submit_chol_panel(q, S, n, k0, b);
      submit_chol_update(q, S, n, k0, b);
    }
  }
  for (int t = 0; t < nt; ++t) {
    const int k0 = t * kTile, b = std::min(kTile, n - k0);
    submit_fwd_diag(q, S, n, k0, b, x);
    if (n - k0 - b > 0) submit_fwd_update(q, S, n, k0, b, x);
  }
  for (int t = nt - 1; t >= 0; --t) {
    const int k0 = t * kTile, b = std::min(kTile, n - k0);
    submit_bwd_diag(q, S, n, k0, b, x);
    if (k0 > 0) submit_bwd_update(q, S, n, k0, b, x);
  }
}

// Sparse back-substitution + point LM predicted reduction (cuVSLAM make_prediction)
void submit_back_substitute(sycl::queue& q, const float* W, const float* Vinv, const float* Vdiag,
                            const float* bp, const float* dc, int C, int P, int K_vis, float lambda,
                            float* dp, CostStats* stats) {
  const int groups = (P + kBlock - 1) / kBlock;
  q.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
    const int p = item.get_global_id(0);
    float local_pred = 0.f;
    if (p < P) {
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
      local_pred = d0 * (g0 + lambda * Vdiag[3 * p + 0] * d0) +
                   d1 * (g1 + lambda * Vdiag[3 * p + 1] * d1) +
                   d2 * (g2 + lambda * Vdiag[3 * p + 2] * d2);
    }
    const float sum = sycl::reduce_over_group(item.get_group(), local_pred, sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>(stats->pred_reduction)
          .fetch_add(sum);
    }
  });
}

// SE(3) exponential map update + camera LM predicted reduction (cuVSLAM sba_v1 + make_prediction)
void submit_update_poses_se3(sycl::queue& q, const float* pose_cur, const float* dc, const float* U,
                             const float* bc, int C, float lambda, float* pose_try,
                             CostStats* stats) {
  const int groups = (C + kBlock - 1) / kBlock;
  q.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
    const int c = item.get_global_id(0);
    float local_pred = 0.f;
    if (c < C) {
      const float* tc = pose_cur + 12 * c;
      float* tt = pose_try + 12 * c;
      if (c == 0) {
        for (int i = 0; i < 12; ++i) tt[i] = tc[i];
      } else {
        for (int i = 0; i < 6; ++i) {
          const float d = dc[6 * c + i];
          local_pred += d * (bc[6 * c + i] + lambda * U[c * 36 + i * 6 + i] * d);
        }

        const float wx = dc[6 * c + 0], wy = dc[6 * c + 1], wz = dc[6 * c + 2];
        const float vx = dc[6 * c + 3], vy = dc[6 * c + 4], vz = dc[6 * c + 5];
        const float th2 = wx * wx + wy * wy + wz * wz;
        const float th = sycl::sqrt(th2);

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
          const float co = sycl::cos(th), si = sycl::sin(th);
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
    }
    const float sum = sycl::reduce_over_group(item.get_group(), local_pred, sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>(stats->pred_reduction)
          .fetch_add(sum);
    }
  });
}

void submit_update_points(sycl::queue& q, const float* pts_cur, const float* dp, int npts,
                          float* pts_try) {
  const int groups = (npts + kBlock - 1) / kBlock;
  q.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
    const int idx = item.get_global_id(0);
    if (idx < npts) pts_try[idx] = pts_cur[idx] + dp[idx];
  });
}

// Sparse GPU-side reduction of Student-t robust cost, squared reprojection error, and near-plane skips
void submit_compute_cost(sycl::queue& q, const float* pose, const float* pts, const float* uobs,
                         int C, int P, int K_vis, CostStats* stats) {
  const int groups = (P + kBlock - 1) / kBlock;
  const size_t nobs = static_cast<size_t>(P) * K_vis;
  q.parallel_for(sycl::nd_range<1>(groups * kBlock, kBlock), [=](sycl::nd_item<1> item) {
    const int p = item.get_global_id(0);
    float s_rob = 0.f;
    float s_sq = 0.f;
    int n_skip = 0;
    if (p < P) {
      const float X[3] = {pts[3 * p], pts[3 * p + 1], pts[3 * p + 2]};
      const int cs = cam_start(p, C, P, K_vis);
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
    }
    const auto group = item.get_group();
    s_rob = sycl::reduce_over_group(group, s_rob, sycl::plus<float>());
    s_sq = sycl::reduce_over_group(group, s_sq, sycl::plus<float>());
    n_skip = sycl::reduce_over_group(group, n_skip, sycl::plus<int>());
    if (item.get_local_id(0) == 0) {
      sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>(stats->robust_cost)
          .fetch_add(s_rob);
      sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                       sycl::access::address_space::global_space>(stats->sq_err)
          .fetch_add(s_sq);
      if (n_skip > 0) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(stats->num_skipped)
            .fetch_add(n_skip);
      }
    }
  });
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

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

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

  float* d_pose_a = sycl::malloc_device<float>(12 * C, q);
  float* d_pose_b = sycl::malloc_device<float>(12 * C, q);
  float* d_pts_a = sycl::malloc_device<float>(3 * P, q);
  float* d_pts_b = sycl::malloc_device<float>(3 * P, q);
  float* d_uobs = sycl::malloc_device<float>(2 * nobs, q);
  float* d_W = sycl::malloc_device<float>(wy_elems, q);
  float* d_Y = sycl::malloc_device<float>(wy_elems, q);
  float* d_Vinv = sycl::malloc_device<float>(9 * P, q);
  float* d_Vdiag = sycl::malloc_device<float>(3 * P, q);
  float* d_bp = sycl::malloc_device<float>(3 * P, q);
  float* d_U = sycl::malloc_device<float>(36 * C, q);
  float* d_bc = sycl::malloc_device<float>(6 * C, q);
  float* d_S = sycl::malloc_device<float>(static_cast<size_t>(n) * n, q);
  float* d_rhs = sycl::malloc_device<float>(n, q);
  float* d_dc = sycl::malloc_device<float>(n, q);
  float* d_dp = sycl::malloc_device<float>(3 * P, q);
  CostStats* d_stats = sycl::malloc_device<CostStats>(1, q);
  if (!d_pose_a || !d_pose_b || !d_pts_a || !d_pts_b || !d_uobs || !d_W || !d_Y || !d_Vinv ||
      !d_Vdiag || !d_bp || !d_U || !d_bc || !d_S || !d_rhs || !d_dc || !d_dp || !d_stats) {
    fprintf(stderr, "USM device allocation failed\n");
    for (float* p : {d_pose_a, d_pose_b, d_pts_a, d_pts_b, d_uobs, d_W, d_Y, d_Vinv, d_Vdiag,
                     d_bp, d_U, d_bc, d_S, d_rhs, d_dc, d_dp}) {
      if (p) sycl::free(p, q);
    }
    if (d_stats) sycl::free(d_stats, q);
    return 1;
  }
  q.memcpy(d_uobs, uobs.data(), sizeof(float) * 2 * nobs);
  q.memset(d_W, 0, sizeof(float) * wy_elems);
  q.memset(d_Y, 0, sizeof(float) * wy_elems);
  q.wait();

  auto eval_cost = [&](const float* pose, const float* pts, bool reset_all) {
    if (reset_all) q.memset(d_stats, 0, sizeof(CostStats));
    submit_compute_cost(q, pose, pts, d_uobs, C, P, K_vis, d_stats);
    CostStats h_stats;
    q.memcpy(&h_stats, d_stats, sizeof(CostStats)).wait();
    return h_stats;
  };

  double total_us = 0.0;
  size_t total_iters = 0;
  double init_sq_err = 0.0, final_sq_err = 0.0;
  const double pass_sq_thresh = static_cast<double>(kPassRmse) * kPassRmse * 2.0 * nobs;

  for (int rep = -1; rep < repeat; ++rep) {  // rep == -1 is a warmup solve
    float *pose = d_pose_a, *pts = d_pts_a;
    float *pose_t = d_pose_b, *pts_t = d_pts_b;
    q.memcpy(pose, pose_init.data(), sizeof(float) * 12 * C);
    q.memcpy(pts, pts_init.data(), sizeof(float) * 3 * P);
    q.wait();

    CostStats cur = eval_cost(pose, pts, true);
    if (rep == 0) init_sq_err = cur.sq_err;
    float lambda = kLambda0;
    float nu = 2.f;
    int iters_done = 0;

    auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < kMaxLmIters; ++it) {
      ++iters_done;
      q.memset(d_stats, 0, sizeof(CostStats));
      q.memset(d_U, 0, sizeof(float) * 36 * C);
      q.memset(d_bc, 0, sizeof(float) * 6 * C);
      submit_build_points_and_cameras(q, pose, pts, d_uobs, C, P, K_vis, lambda, d_U, d_bc, d_W,
                                      d_Vinv, d_Vdiag, d_bp);
      submit_compute_y(q, d_W, d_Vinv, C, P, K_vis, d_Y);
      submit_build_schur(q, d_U, d_Y, d_W, C, P, K_vis, lambda, d_S);
      submit_build_rhs(q, d_bc, d_Y, d_bp, C, P, d_rhs);
      cholesky_solve(q, d_S, d_rhs, n, d_dc, &d_stats->chol_fail);
      submit_back_substitute(q, d_W, d_Vinv, d_Vdiag, d_bp, d_dc, C, P, K_vis, lambda, d_dp,
                             d_stats);
      submit_update_poses_se3(q, pose, d_dc, d_U, d_bc, C, lambda, pose_t, d_stats);
      submit_update_points(q, pts, d_dp, 3 * P, pts_t);
      const CostStats tried = eval_cost(pose_t, pts_t, false);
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
    q.wait();
    auto end = std::chrono::steady_clock::now();

    if (rep >= 0) {
      total_us += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1e-3;
      total_iters += iters_done;
    }
    if (rep == repeat - 1) {
      std::vector<float> pose_opt(12 * C), pts_opt(3 * P);
      q.memcpy(pose_opt.data(), pose, sizeof(float) * 12 * C).wait();
      q.memcpy(pts_opt.data(), pts, sizeof(float) * 3 * P).wait();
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

  sycl::free(d_pose_a, q);
  sycl::free(d_pose_b, q);
  sycl::free(d_pts_a, q);
  sycl::free(d_pts_b, q);
  sycl::free(d_uobs, q);
  sycl::free(d_W, q);
  sycl::free(d_Y, q);
  sycl::free(d_Vinv, q);
  sycl::free(d_Vdiag, q);
  sycl::free(d_bp, q);
  sycl::free(d_U, q);
  sycl::free(d_bc, q);
  sycl::free(d_S, q);
  sycl::free(d_rhs, q);
  sycl::free(d_dc, q);
  sycl::free(d_dp, q);
  sycl::free(d_stats, q);

  return (final_rmse < kPassRmse) ? 0 : 1;
}
