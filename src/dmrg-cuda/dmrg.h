// Host-side driver shared by the CUDA, HIP and SYCL versions of dmrg.
//
// Mixed-precision FP64 emulation for DMRG, after arXiv:2510.04795.
//
// Every matrix product goes through Backend::dgemm(), which runs either native
// FP64, a software Ozaki-I emulation with S INT8 slices, or (cuBLAS only) the
// vendor's fixed-point emulation with 8S-1 mantissa bits.
//
//   Stage 1  square DGEMM sweep over S
//   Stage 2  rectangular and symmetry-sector shaped contractions
//   Stage 3  Lanczos on a superblock Hamiltonian, stopped on the residual
//   Stage 4  density-matrix eigensolver (the "SVD" step), native and emulated
//   Stage 5  two-site DMRG sweeps on a Heisenberg chain
//
// A Backend provides:
//   double* alloc(size_t);  void release(double*);  void sync();
//   void upload(double*, const double*, size_t);
//   void download(double*, const double*, size_t);
//   void axpby(size_t n, double a, const double* x, double b, double* y);
//   void dgemm(Mode, int M, int N, int K, const double* A, const double* B,
//              double* C);                 // column-major, tight strides
//   bool has_vendor_emulation() const;

#ifndef DMRG_H
#define DMRG_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

enum class Kind { Native, Ozaki, VendorEager, VendorPerformant };

struct Mode {
  Kind kind = Kind::Native;
  int S = 0;
};

// Fixed-point fraction bits held by S balanced INT8 digits, not counting the
// sign: one fewer than the 8S-1 mantissa bits of the paper. The leading digit stays within +/-65, so
// carries out of the lower digits can never overflow it.
static constexpr int fraction_bits(int S) { return 8 * S - 2; }

// Digit products on one anti-diagonal share a scale and are summed in INT32.
// |digit| <= 128, so K * (number of products) must stay below 2^31 / 2^14.
static constexpr int kMaxInt32Terms = 131071;

static constexpr int kMaxLanczos = 100;

typedef std::vector<double> Matrix;

static inline double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline double rel_frobenius(const Matrix& ref, const Matrix& got) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = got[i] - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Accepted relative error of one emulated product of well-scaled matrices.
static inline double gemm_tolerance(int S) {
  return 16.0 * std::ldexp(1.0, -fraction_bits(S)) + 1e-14;
}

static inline Matrix transposed(int M, int N, const Matrix& A) {
  Matrix T(A.size());
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < M; ++i)
      T[j + static_cast<size_t>(i) * N] = A[i + static_cast<size_t>(j) * M];
  return T;
}

// Host-resident product computed on the device.
template <class Backend>
static Matrix host_gemm(Backend& be, Mode mode, int M, int N, int K,
                        const Matrix& A, const Matrix& B) {
  size_t na = static_cast<size_t>(M) * K, nb = static_cast<size_t>(K) * N,
         nc = static_cast<size_t>(M) * N;
  double* dA = be.alloc(na);
  double* dB = be.alloc(nb);
  double* dC = be.alloc(nc);
  be.upload(dA, A.data(), na);
  be.upload(dB, B.data(), nb);
  be.dgemm(mode, M, N, K, dA, dB, dC);
  Matrix C(nc);
  be.download(C.data(), dC, nc);
  be.release(dA);
  be.release(dB);
  be.release(dC);
  return C;
}

//------------------------------------------------------------------------------
// Symmetric eigensolvers
//------------------------------------------------------------------------------

// Implicit QL for a symmetric tridiagonal matrix: diagonal d, subdiagonal e
// (e[i] couples i and i+1). Z holds nz rows and is rotated in place.
// Eigenvalues are returned in ascending order with matching columns of Z.
static bool tridiag_ql(int n, std::vector<double>& d, std::vector<double>& e,
                       int nz, Matrix& Z) {
  e.resize(n, 0.0);
  e[n - 1] = 0.0;
  // Deflate relative to the matrix norm: density matrices have eigenvalues far
  // below eps * norm, for which a neighbour-relative test may never succeed.
  double norm = 0.0;
  for (int i = 0; i < n; ++i) norm = std::max(norm, std::fabs(d[i]) + std::fabs(e[i]));
  const double small = 1.1e-16 * norm;
  for (int l = 0; l < n; ++l) {
    for (int iter = 0;; ++iter) {
      int m = l;
      while (m < n - 1 && std::fabs(e[m]) > small) ++m;
      if (m == l) break;
      if (iter == 60) return false;
      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
      double s = 1.0, c = 1.0, p = 0.0;
      int i = m - 1;
      for (; i >= l; --i) {
        double f = s * e[i], b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0.0) {
          d[i + 1] -= p;
          e[m] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        double* z0 = Z.data() + static_cast<size_t>(i) * nz;
        double* z1 = z0 + nz;
        for (int k = 0; k < nz; ++k) {
          double t = z1[k];
          z1[k] = s * z0[k] + c * t;
          z0[k] = c * z0[k] - s * t;
        }
      }
      if (r == 0.0 && i >= l) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return d[a] < d[b]; });
  std::vector<double> ds(n);
  Matrix Zs(Z.size());
  for (int j = 0; j < n; ++j) {
    ds[j] = d[order[j]];
    std::copy_n(Z.begin() + static_cast<size_t>(order[j]) * nz, nz,
                Zs.begin() + static_cast<size_t>(j) * nz);
  }
  d.swap(ds);
  Z.swap(Zs);
  return true;
}

// Dense symmetric eigensolver: blocked Householder tridiagonalization, QL, and
// blocked back-transformation. As in a GPU syevd, the trailing updates and the
// back-transformation are matrix products and follow `mode`; panels and QL stay
// in native FP64 on the host. A is destroyed.
template <class Backend>
static bool sym_eig(Backend& be, Mode mode, int n, Matrix& A,
                    std::vector<double>& w, Matrix& Z) {
  const int nb = 32;
  auto at = [n](int i, int j) { return i + static_cast<size_t>(j) * n; };
  Matrix V(static_cast<size_t>(n) * n, 0.0);
  std::vector<double> tau(n, 0.0), d(n, 0.0), e(n, 0.0);

  for (int j0 = 0; j0 < n; j0 += nb) {
    const int b = std::min(nb, n - j0);
    Matrix W(static_cast<size_t>(n) * b, 0.0);
    for (int k = 0; k < b; ++k) {
      const int j = j0 + k;
      double* a = &A[at(0, j)];
      for (int l = 0; l < k; ++l) {
        const double* v = &V[at(0, j0 + l)];
        const double* wl = &W[at(0, l)];
        for (int i = j; i < n; ++i) a[i] -= v[i] * wl[j] + wl[i] * v[j];
      }
      d[j] = a[j];
      if (j + 1 >= n) break;

      // Reflector annihilating a[j+2 .. n-1].
      double tail = 0.0;
      for (int i = j + 2; i < n; ++i) tail += a[i] * a[i];
      double alpha = a[j + 1];
      double* v = &V[at(0, j)];
      if (tail <= 1e-290) {  // also skips sums of squares that underflow
        e[j] = alpha;
        continue;
      }
      double beta = -std::copysign(std::sqrt(alpha * alpha + tail), alpha);
      tau[j] = (beta - alpha) / beta;
      v[j + 1] = 1.0;
      for (int i = j + 2; i < n; ++i) v[i] = a[i] / (alpha - beta);
      e[j] = beta;

      // w = tau * (A - V W^T - W V^T) v, then symmetrize.
      double* wk = &W[at(0, k)];
      for (int c = j + 1; c < n; ++c) {
        const double* col = &A[at(0, c)];
        const double vc = v[c];
        for (int i = j + 1; i < n; ++i) wk[i] += col[i] * vc;
      }
      for (int l = 0; l < k; ++l) {
        const double* vl = &V[at(0, j0 + l)];
        const double* wl = &W[at(0, l)];
        double wv = 0.0, vv = 0.0;
        for (int i = j + 1; i < n; ++i) {
          wv += wl[i] * v[i];
          vv += vl[i] * v[i];
        }
        for (int i = j + 1; i < n; ++i) wk[i] -= vl[i] * wv + wl[i] * vv;
      }
      double dot = 0.0;
      for (int i = j + 1; i < n; ++i) {
        wk[i] *= tau[j];
        dot += wk[i] * v[i];
      }
      for (int i = j + 1; i < n; ++i) wk[i] -= 0.5 * tau[j] * dot * v[i];
    }

    const int t = j0 + b, m = n - t;
    if (m > 0) {
      Matrix L(static_cast<size_t>(m) * b), R(static_cast<size_t>(b) * m);
      for (int k = 0; k < b; ++k)
        for (int i = 0; i < m; ++i) {
          L[i + static_cast<size_t>(k) * m] = V[at(t + i, j0 + k)];
          R[k + static_cast<size_t>(i) * b] = W[at(t + i, k)];
        }
      Matrix U = host_gemm(be, mode, m, m, b, L, R);
      for (int c = 0; c < m; ++c)
        for (int i = 0; i < m; ++i)
          A[at(t + i, t + c)] -= U[i + static_cast<size_t>(c) * m] +
                                 U[c + static_cast<size_t>(i) * m];
    }
  }

  w = d;
  Z.assign(static_cast<size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) Z[at(i, i)] = 1.0;
  if (!tridiag_ql(n, w, e, n, Z)) return false;

  for (int j0 = ((n - 1) / nb) * nb; j0 >= 0; j0 -= nb) {
    const int b = std::min(nb, n - j0);
    Matrix Vb(V.begin() + at(0, j0), V.begin() + at(0, j0) + static_cast<size_t>(n) * b);
    std::vector<double> T(static_cast<size_t>(b) * b, 0.0);
    for (int k = 0; k < b; ++k) {
      T[k + k * b] = tau[j0 + k];
      std::vector<double> vtv(k, 0.0);
      for (int l = 0; l < k; ++l)
        for (int i = 0; i < n; ++i) vtv[l] += Vb[at(i, l)] * Vb[at(i, k)];
      for (int r = 0; r < k; ++r) {
        double sum = 0.0;
        for (int l = r; l < k; ++l) sum += T[r + l * b] * vtv[l];
        T[r + k * b] = -tau[j0 + k] * sum;
      }
    }
    Matrix VtZ = host_gemm(be, mode, b, n, n, transposed(n, b, Vb), Z);
    Matrix TVtZ(VtZ.size(), 0.0);
    for (int c = 0; c < n; ++c)
      for (int l = 0; l < b; ++l)
        for (int r = 0; r <= l; ++r)
          TVtZ[r + static_cast<size_t>(c) * b] +=
              T[r + l * b] * VtZ[l + static_cast<size_t>(c) * b];
    Matrix U = host_gemm(be, mode, n, n, b, Vb, TVtZ);
    for (size_t i = 0; i < Z.size(); ++i) Z[i] -= U[i];
  }
  return true;
}

//------------------------------------------------------------------------------
// Superblock Hamiltonian: H(X) = HL X + X HR + sum_k c_k A_k X B_k
//------------------------------------------------------------------------------

struct Superblock {
  struct Term {
    double coef;
    Matrix A, B;
  };
  int nl = 0, nr = 0;
  Matrix HL, HR;
  std::vector<Term> terms;
};

struct LanczosResult {
  double energy = 0.0;
  double residual = 0.0;
  int iterations = 0;
  bool converged = false;
  double operator_ms = 0.0;  // device time applying H, without transfers
  Matrix state;
};

template <class Backend>
class SuperblockOperator {
 public:
  SuperblockOperator(Backend& backend, const Superblock& sb)
      : be(backend), nl(sb.nl), nr(sb.nr), n(static_cast<size_t>(sb.nl) * sb.nr) {
    HL = put(sb.HL);
    HR = put(sb.HR);
    for (const auto& t : sb.terms) terms.push_back({t.coef, put(t.A), put(t.B)});
    X = be.alloc(n);
    Y = be.alloc(n);
    T1 = be.alloc(n);
    T2 = be.alloc(n);
  }
  SuperblockOperator(const SuperblockOperator&) = delete;
  SuperblockOperator& operator=(const SuperblockOperator&) = delete;
  ~SuperblockOperator() {
    be.sync();
    for (double* p : {HL, HR, X, Y, T1, T2}) be.release(p);
    for (auto& t : terms) {
      be.release(t.A);
      be.release(t.B);
    }
  }

  void apply(Mode mode, const Matrix& x, Matrix& y) {
    be.upload(X, x.data(), n);
    be.sync();
    const double t0 = now_ms();
    be.dgemm(mode, nl, nr, nl, HL, X, Y);
    be.dgemm(mode, nl, nr, nr, X, HR, T1);
    be.axpby(n, 1.0, T1, 1.0, Y);
    for (const auto& t : terms) {
      be.dgemm(mode, nl, nr, nl, t.A, X, T1);
      be.dgemm(mode, nl, nr, nr, T1, t.B, T2);
      be.axpby(n, t.coef, T2, 1.0, Y);
    }
    be.sync();
    elapsed_ms += now_ms() - t0;
    be.download(y.data(), Y, n);
  }
  double elapsed() const { return elapsed_ms; }

 private:
  struct DeviceTerm {
    double coef;
    double *A, *B;
  };
  double* put(const Matrix& h) {
    double* p = be.alloc(h.size());
    be.upload(p, h.data(), h.size());
    return p;
  }
  Backend& be;
  int nl, nr;
  size_t n;
  double elapsed_ms = 0.0;
  double *HL, *HR, *X, *Y, *T1, *T2;
  std::vector<DeviceTerm> terms;
};

// Lowest eigenpair. Stops when the residual estimate |beta_m y_m| < eps.
template <class Backend>
static LanczosResult lanczos(Backend& be, Mode mode, const Superblock& sb,
                             double eps, int max_iter) {
  const size_t n = static_cast<size_t>(sb.nl) * sb.nr;
  max_iter = static_cast<int>(std::min<size_t>(max_iter, n));
  SuperblockOperator<Backend> op(be, sb);
  LanczosResult res;
  std::vector<Matrix> basis;
  std::vector<double> alpha, beta, y;
  Matrix q(n), w(n);

  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  double norm = 0.0;
  for (auto& x : q) {
    x = dist(rng);
    norm += x * x;
  }
  norm = std::sqrt(norm);
  for (auto& x : q) x /= norm;

  for (int m = 1; m <= max_iter; ++m) {
    basis.push_back(q);
    op.apply(mode, q, w);
    double a = 0.0;
    for (size_t i = 0; i < n; ++i) a += q[i] * w[i];
    alpha.push_back(a);
    for (size_t i = 0; i < n; ++i) w[i] -= a * q[i];
    if (m > 1) {
      const Matrix& prev = basis[m - 2];
      const double bp = beta.back();
      for (size_t i = 0; i < n; ++i) w[i] -= bp * prev[i];
    }
    double b = 0.0;
    for (size_t i = 0; i < n; ++i) b += w[i] * w[i];
    b = std::sqrt(b);

    std::vector<double> d(alpha), e(beta);
    Matrix Z(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < m; ++i) Z[i + static_cast<size_t>(i) * m] = 1.0;
    if (!tridiag_ql(m, d, e, m, Z)) break;
    y.assign(Z.begin(), Z.begin() + m);
    res.energy = d[0];
    res.residual = std::fabs(b * y[m - 1]);
    res.iterations = m;
    if (res.residual < eps || b < 1e-14) {
      res.converged = true;
      break;
    }
    beta.push_back(b);
    for (size_t i = 0; i < n; ++i) q[i] = w[i] / b;
  }

  res.operator_ms = op.elapsed();
  res.state.assign(n, 0.0);
  for (size_t k = 0; k < y.size(); ++k)
    for (size_t i = 0; i < n; ++i) res.state[i] += y[k] * basis[k][i];
  norm = 0.0;
  for (double x : res.state) norm += x * x;
  norm = std::sqrt(norm);
  for (auto& x : res.state) x /= norm;
  return res;
}

//------------------------------------------------------------------------------
// Two-site DMRG for the open spin-1/2 Heisenberg chain
//------------------------------------------------------------------------------

// Block Hamiltonian and the Sz, S+ operators of its edge site (m x m).
struct Block {
  int m = 0;
  Matrix H, Sz, Sp;
};

static Block single_site() {
  Block b;
  b.m = 2;
  b.H.assign(4, 0.0);
  b.Sz = {0.5, 0.0, 0.0, -0.5};
  b.Sp = {0.0, 0.0, 1.0, 0.0};  // S+|down> = |up>, column-major
  return b;
}

// Add one site. Basis index = 2 * block_state + site_state.
static Block enlarge(const Block& b) {
  const Block s = single_site();
  const int m = b.m, n = 2 * m;
  Block r;
  r.m = n;
  r.H.assign(static_cast<size_t>(n) * n, 0.0);
  r.Sz = r.Sp = r.H;
  for (int j = 0; j < m; ++j)
    for (int i = 0; i < m; ++i) {
      const size_t bij = i + static_cast<size_t>(j) * m, bji = j + static_cast<size_t>(i) * m;
      for (int t = 0; t < 2; ++t)
        for (int u = 0; u < 2; ++u) {
          const size_t idx = (2 * i + u) + static_cast<size_t>(2 * j + t) * n;
          const int ut = u + 2 * t, tu = t + 2 * u;
          double h = b.Sz[bij] * s.Sz[ut] +
                     0.5 * (b.Sp[bij] * s.Sp[tu] + b.Sp[bji] * s.Sp[ut]);
          if (u == t) h += b.H[bij];
          r.H[idx] = h;
          if (i == j) {
            r.Sz[idx] = s.Sz[ut];
            r.Sp[idx] = s.Sp[ut];
          }
        }
    }
  return r;
}

static Superblock join(const Block& L, const Block& R) {
  Superblock sb;
  sb.nl = L.m;
  sb.nr = R.m;
  sb.HL = L.H;
  sb.HR = R.H;
  // Left operators act as A X, right operators O as X O^T.
  Matrix LpT = transposed(L.m, L.m, L.Sp), RpT = transposed(R.m, R.m, R.Sp);
  sb.terms.push_back({1.0, L.Sz, R.Sz});
  sb.terms.push_back({0.5, L.Sp, R.Sp});  // S+_l S-_r
  sb.terms.push_back({0.5, LpT, RpT});    // S-_l S+_r
  return sb;
}

// Rotate an enlarged block into the leading chi eigenvectors of its reduced
// density matrix rho = X X^T, where X is block-major (n x k).
template <class Backend>
static bool truncate(Backend& be, Mode gemm, Mode eig, const Block& b,
                     const Matrix& X, int k, int chi, Block& out) {
  const int n = b.m, keep = std::min(chi, n);
  Matrix rho = host_gemm(be, gemm, n, n, k, X, transposed(n, k, X));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < j; ++i) {
      const size_t ij = i + static_cast<size_t>(j) * n, ji = j + static_cast<size_t>(i) * n;
      rho[ij] = rho[ji] = 0.5 * (rho[ij] + rho[ji]);
    }
  std::vector<double> w;
  Matrix Z;
  if (!sym_eig(be, eig, n, rho, w, Z)) return false;
  Matrix O(Z.end() - static_cast<size_t>(keep) * n, Z.end());
  Matrix OT = transposed(n, keep, O);
  auto rotate = [&](const Matrix& M) {
    return host_gemm(be, gemm, keep, keep, n, OT,
                     host_gemm(be, gemm, n, keep, n, M, O));
  };
  out.m = keep;
  out.H = rotate(b.H);
  out.Sz = rotate(b.Sz);
  out.Sp = rotate(b.Sp);
  return true;
}

struct DmrgResult {
  std::vector<double> energy;  // at the central bond, warm-up then every sweep
  long iterations = 0;
  int solves = 0, unconverged = 0;
  bool ok = true;
  double ms = 0.0;
};

template <class Backend>
static DmrgResult run_dmrg(Backend& be, Mode gemm, Mode eig, int sites, int chi,
                           int sweeps, double eps) {
  DmrgResult out;
  const double t0 = now_ms();
  const int mid = sites / 2 - 1;
  std::vector<Block> left(sites), right(sites);
  left[1] = right[1] = single_site();

  // Optimize the bond between a left block of l sites and a right block of r
  // sites (two free sites in between) and grow the requested side(s).
  auto step = [&](int l, int r, bool grow_left, bool grow_right) {
    Block L = enlarge(left[l]), R = enlarge(right[r]);
    LanczosResult s = lanczos(be, gemm, join(L, R), eps, kMaxLanczos);
    out.iterations += s.iterations;
    out.solves++;
    if (!s.converged) out.unconverged++;
    if (grow_left)
      out.ok = truncate(be, gemm, eig, L, s.state, R.m, chi, left[l + 1]) && out.ok;
    if (grow_right)
      out.ok = truncate(be, gemm, eig, R, transposed(L.m, R.m, s.state), L.m, chi,
                        right[r + 1]) && out.ok;
    return s.energy;
  };

  double e = 0.0;
  for (int l = 1; l <= mid && out.ok; ++l) e = step(l, l, true, true);
  out.energy.push_back(e);

  for (int sweep = 0; sweep < sweeps && out.ok; ++sweep) {
    for (int l = mid; l <= sites - 3 && out.ok; ++l) step(l, sites - 2 - l, true, false);
    for (int r = 1; r <= sites - 3 && out.ok; ++r) step(sites - 2 - r, r, false, true);
    for (int l = 1; l <= mid && out.ok; ++l) e = step(l, sites - 2 - l, true, false);
    out.energy.push_back(e);
  }
  out.ms = now_ms() - t0;
  return out;
}

//------------------------------------------------------------------------------
// Benchmark stages
//------------------------------------------------------------------------------

// Emulation errors can break the variational bound and push the energy below
// the native result; differences at the level of the residual are ignored.
static inline const char* below_native(double de) {
  return de < -1e-6 ? "  BELOW NATIVE (non-variational)" : "";
}

struct Checker {
  bool pass = true;
  void require(bool ok, const char* what, int S) {
    if (ok) return;
    printf("  CHECK FAILED: %s (S=%d)\n", what, S);
    pass = false;
  }
};

template <class Backend>
static void time_contraction(Backend& be, Checker& check, std::mt19937_64& rng,
                             const char* name, int batch, int M, int N, int K,
                             int repeat, const std::vector<int>& slices) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const size_t a = static_cast<size_t>(M) * K, b = static_cast<size_t>(K) * N,
               c = static_cast<size_t>(M) * N;
  Matrix hA(a * batch), hB(b * batch), ref(c * batch), got(c * batch);
  for (auto& x : hA) x = dist(rng);
  for (auto& x : hB) x = dist(rng);
  double* dA = be.alloc(hA.size());
  double* dB = be.alloc(hB.size());
  double* dC = be.alloc(ref.size());
  be.upload(dA, hA.data(), hA.size());
  be.upload(dB, hB.data(), hB.size());

  auto measure = [&](Mode mode, Matrix& result) {
    double t0 = 0.0;
    for (int r = 0; r <= repeat; ++r) {
      if (r == 1) {  // first pass is warm-up
        be.sync();
        t0 = now_ms();
      }
      for (int i = 0; i < batch; ++i)
        be.dgemm(mode, M, N, K, dA + i * a, dB + i * b, dC + i * c);
    }
    be.sync();
    double ms = (now_ms() - t0) / repeat;
    be.download(result.data(), dC, result.size());
    return ms;
  };

  const double tflop = 2.0 * batch * M * N * K * 1e-9;  // TFLOP/s = tflop / ms
  double t_ref = measure({Kind::Native, 0}, ref);
  printf("%s: %d x (%d x %d x %d)\n", name, batch, M, N, K);
  printf("  %-22s %9.3f ms %8.3f TFLOP/s\n", "native FP64", t_ref, tflop / t_ref);

  std::vector<std::pair<Kind, const char*>> kinds = {{Kind::Ozaki, "Ozaki-I"}};
  if (be.has_vendor_emulation()) {
    kinds.push_back({Kind::VendorEager, "vendor eager"});
    kinds.push_back({Kind::VendorPerformant, "vendor performant"});
  }
  for (const auto& k : kinds)
    for (int S : slices) {
      double ms = measure({k.first, S}, got);
      double err = rel_frobenius(ref, got);
      printf("  %-17s S=%d  %9.3f ms %8.3f TFLOP/s  speedup %5.2f  rel_err %.2e\n",
             k.second, S, ms, tflop / ms, t_ref / ms, err);
      check.require(err <= gemm_tolerance(S), "contraction error", S);
    }
  be.release(dA);
  be.release(dB);
  be.release(dC);
}

// Symmetric operator with a well separated lowest state.
static Matrix gapped_operator(int n, std::mt19937_64& rng, double low) {
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  Matrix H(static_cast<size_t>(n) * n);
  const double off = 0.2 / std::sqrt(static_cast<double>(n));
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < j; ++i)
      H[i + static_cast<size_t>(j) * n] = H[j + static_cast<size_t>(i) * n] = off * dist(rng);
    H[j + static_cast<size_t>(j) * n] = j == 0 ? low : -1.0 + 2.0 * j / n;
  }
  return H;
}

template <class Backend>
static bool run_benchmark(Backend& be, int D, int repeat) {
  Checker check;
  std::mt19937_64 rng(42);
  const std::vector<int> all = {2, 3, 4, 5, 6, 7}, some = {2, 3, 4, 6};

  printf("=== Stage 1: DGEMM ===\n");
  time_contraction(be, check, rng, "square", 1, D, D, D, repeat, all);

  printf("\n=== Stage 2: DMRG contraction shapes ===\n");
  time_contraction(be, check, rng, "rectangular", 1, D, D / 4, D / 2, repeat, some);
  time_contraction(be, check, rng, "symmetry sectors", 32, D / 8, D / 8, D / 8, repeat, some);

  const double eps = 1e-5;
  {
    const int n = std::min(D / 4, 4096);  // bounds the Krylov basis kept on the host
    printf("\n=== Stage 3: Lanczos, superblock %d x %d, residual < %.0e ===\n", n, n, eps);
    Superblock sb;
    sb.nl = sb.nr = n;
    sb.HL = gapped_operator(n, rng, -2.0);
    sb.HR = gapped_operator(n, rng, -2.0);
    for (int k = 0; k < 3; ++k)
      sb.terms.push_back({0.1, gapped_operator(n, rng, -1.0), gapped_operator(n, rng, -1.0)});
    auto run = [&](Mode mode, const char* label, double e_ref) {
      double t0 = now_ms();
      LanczosResult r = lanczos(be, mode, sb, eps, kMaxLanczos);
      double ms = now_ms() - t0;
      printf("  %-14s E0 %.12f", label, r.energy);
      if (mode.kind != Kind::Native) printf("  dE %+.2e", r.energy - e_ref);
      printf("  iterations %3d  operator %9.2f ms  total %9.2f ms%s%s\n",
             r.iterations, r.operator_ms, ms,
             r.converged ? "" : "  NOT CONVERGED",
             mode.kind == Kind::Native ? "" : below_native(r.energy - e_ref));
      return r;
    };
    LanczosResult ref = run({}, "native FP64", 0.0);
    check.require(ref.converged, "native Lanczos convergence", 0);
    for (int S : some) {
      char label[32];
      snprintf(label, sizeof(label), "Ozaki-I S=%d", S);
      LanczosResult r = run({Kind::Ozaki, S}, label, ref.energy);
      // Digits are rounded relative to each row's maximum (order 1 here), so the
      // operator error is at most about n * 2^-fraction_bits. S = 2 is expected
      // to stall and is only printed.
      if (S >= 3)
        check.require(r.converged && std::fabs(r.energy - ref.energy) <=
                                         n * std::ldexp(1.0, -fraction_bits(S)) + 1e-9,
                      "Lanczos energy", S);
    }
  }

  {
    const int n = std::max(64, D / 16), m = 2 * n;
    printf("\n=== Stage 4: density-matrix eigensolver, n = %d ===\n", n);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    Matrix X(static_cast<size_t>(n) * m);
    double norm = 0.0;
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < n; ++i) {
        double x = dist(rng) * std::pow(10.0, -4.0 * i / n);
        X[i + static_cast<size_t>(j) * n] = x;
        norm += x * x;
      }
    for (auto& x : X) x /= std::sqrt(norm);
    const Matrix XT = transposed(n, m, X);

    auto solve = [&](Mode gemm, Mode eig, std::vector<double>& w, double& orth, double& ms) {
      double t0 = now_ms();
      Matrix rho = host_gemm(be, gemm, n, n, m, X, XT), Z;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i) {
          const size_t ij = i + static_cast<size_t>(j) * n, ji = j + static_cast<size_t>(i) * n;
          rho[ij] = rho[ji] = 0.5 * (rho[ij] + rho[ji]);
        }
      bool ok = sym_eig(be, eig, n, rho, w, Z);
      ms = now_ms() - t0;
      if (!ok) return false;
      Matrix G = host_gemm(be, Mode{}, n, n, n, transposed(n, n, Z), Z);
      orth = 0.0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          orth = std::max(orth, std::fabs(G[i + static_cast<size_t>(j) * n] - (i == j)));
      return true;
    };
    std::vector<double> w_ref, w;
    double orth = 0.0, ms = 0.0;
    bool ok = solve({}, {}, w_ref, orth, ms);
    check.require(ok && orth < 1e-11, "native eigensolver", 0);
    printf("  %-34s orthogonality %.1e  %8.2f ms\n", "native FP64", orth, ms);
    for (int S : some)
      for (bool emulated : {false, true}) {
        const Mode oz{Kind::Ozaki, S};
        ok = solve(oz, emulated ? oz : Mode{}, w, orth, ms);
        double err = 0.0;
        for (int i = 0; ok && i < n; ++i) err = std::max(err, std::fabs(w[i] - w_ref[i]));
        err /= w_ref[n - 1];
        printf("  Ozaki-I S=%d, %-8s eigensolver  orthogonality %.1e  %8.2f ms"
               "  eigenvalue err %.1e\n",
               S, emulated ? "emulated" : "native", orth, ms, err);
        // Rounding errors accumulate over the reflectors, roughly as sqrt(n).
        const double tol = 256.0 * std::sqrt(std::max(1.0, n / 256.0)) *
                               std::ldexp(1.0, -fraction_bits(S)) + 1e-12;
        check.require(ok && err <= tol && orth <= tol + 1e-11, "eigensolver", S);
      }
  }

  {
    const int sites = 20, sweeps = 2, chi = std::min(128, std::max(16, D / 64));
    printf("\n=== Stage 5: two-site DMRG, %d-site Heisenberg chain, chi = %d ===\n", sites, chi);
    DmrgResult ref = run_dmrg(be, {}, {}, sites, chi, sweeps, eps);
    const double e_ref = ref.energy.back();
    check.require(ref.ok && ref.unconverged == 0, "native DMRG convergence", 0);
    // Ground-state energy of the open 20-site chain by exact diagonalization.
    const double e_exact = -8.682473334399;
    check.require(std::fabs(e_ref - e_exact) < 1e-5, "native DMRG energy", 0);
    printf("  %-28s E %.10f                iterations/solve %.1f  %8.0f ms\n",
           "native FP64", e_ref, double(ref.iterations) / ref.solves, ref.ms);
    for (int S : some)
      for (bool emulated : {false, true}) {
        const Mode oz{Kind::Ozaki, S};
        DmrgResult r = run_dmrg(be, oz, emulated ? oz : Mode{}, sites, chi, sweeps, eps);
        const double e = r.energy.back(), de = e - e_ref;
        printf("  Ozaki-I S=%d, eig %-8s    E %.10f  dE %+.2e  iterations/solve %.1f  %8.0f ms%s%s\n",
               S, emulated ? "emulated" : "native", e, de, double(r.iterations) / r.solves,
               r.ms, !r.ok ? "  EIGENSOLVER FAILED" : r.unconverged ? "  NOT CONVERGED" : "",
               below_native(de));
        // The paper finds S = 2 unusable and S = 3 problem dependent, so those
        // are only printed.
        if (S >= 4)
          check.require(r.ok && r.unconverged == 0 && std::fabs(de) < 1e-6, "DMRG energy", S);
      }
  }

  printf("\n%s\n", check.pass ? "PASS" : "FAIL");
  return check.pass;
}

static inline void parse_args(int argc, char** argv, int& D, int& repeat) {
  D = argc > 1 ? std::atoi(argv[1]) : 1024;
  repeat = argc > 2 ? std::atoi(argv[2]) : 5;
  if (argc > 3 || D < 256 || D > 32768 || D % 64 != 0 || repeat < 1) {
    printf("Usage: %s <bond dimension: multiple of 64 in [256, 32768]> <repeat>\n", argv[0]);
    std::exit(1);
  }
}

#endif
