// The Mean-CVaR portfolio problem of
// https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization
// (src/cvar_optimizer.py, _setup_cuopt_problem) written as the linear program
//
//   minimize    c^T x
//   subject to  con_lb <= A x <= con_ub,  var_lb <= x <= var_ub
//
// The model, its parameters, and the order of the variables and constraints
// follow notebooks/cvar_basic.ipynb. The notebook downloads stock prices, which
// are not redistributed here: synthetic daily returns take their place.

#ifndef CVAR_H
#define CVAR_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <vector>

struct csr_t {
  int rows = 0, cols = 0;
  std::vector<int> offsets, indices;
  std::vector<double> values;
};

struct lp_t {
  csr_t A, At;
  std::vector<double> c, con_lb, con_ub, var_lb, var_ub;
};

// std::normal_distribution differs among standard libraries; this does not
class normal_rng {
 public:
  explicit normal_rng(uint64_t seed) : gen(seed) {}
  double uniform() { return (gen() >> 11) * 0x1.0p-53; }  // [0, 1)
  double operator()()
  {
    const double r = std::sqrt(-2.0 * std::log(1.0 - uniform()));
    return r * std::cos(6.283185307179586 * uniform());
  }

 private:
  std::mt19937_64 gen;
};

inline csr_t transpose(const csr_t& A)
{
  csr_t T;
  T.rows = A.cols;
  T.cols = A.rows;
  T.offsets.assign(T.rows + 1, 0);
  T.indices.resize(A.indices.size());
  T.values.resize(A.values.size());
  for (int j : A.indices) T.offsets[j + 1]++;
  for (int i = 0; i < T.rows; i++) T.offsets[i + 1] += T.offsets[i];
  std::vector<int> next(T.offsets.begin(), T.offsets.end() - 1);
  for (int i = 0; i < A.rows; i++) {
    for (int k = A.offsets[i]; k < A.offsets[i + 1]; k++) {
      const int p = next[A.indices[k]]++;
      T.indices[p] = i;
      T.values[p] = A.values[k];
    }
  }
  return T;
}

inline lp_t make_cvar_problem(const int num_assets, const int num_scen)
{
  // Parameters in the notebook
  const double w_min = -0.3, w_max = 0.4;    // "others"
  const double w0_min = 0.1, w0_max = 0.6;   // one asset (NVDA) has its own bounds
  const double c_min = 0.0, c_max = 0.2;     // cash
  const double L_tar = 1.6;                  // leverage
  const double confidence = 0.95;
  const double bandwidth = 0.01;             // Gaussian kernel density estimate
  const double inf = std::numeric_limits<double>::infinity();

  // Daily returns in three years (252 trading days each): a market factor, a
  // factor for each of the 11 sectors, and noise
  const int num_days = 756, num_sectors = 11;
  normal_rng rng(2026);
  std::vector<double> market(num_days), sector(num_days * num_sectors);
  for (double& v : market) v = 0.0110 * rng();
  for (double& v : sector) v = 0.0070 * rng();

  std::vector<double> returns((size_t)num_days * num_assets), mean(num_assets, 0.0);
  for (int i = 0; i < num_assets; i++) {
    const double drift = 0.0004 + 0.0006 * rng();
    const double beta  = 1.0 + 0.3 * rng();
    const double noise = 0.0100 + 0.0120 * rng.uniform();
    for (int d = 0; d < num_days; d++) {
      const double r = drift + beta * market[d] + sector[d * num_sectors + i % num_sectors] +
                       noise * rng();
      returns[(size_t)d * num_assets + i] = r;
      mean[i] += r / num_days;
    }
  }

  // Scenarios: samples from the kernel density estimate of the returns
  std::vector<double> R((size_t)num_scen * num_assets);
  for (int j = 0; j < num_scen; j++) {
    const size_t d = (size_t)(rng.uniform() * num_days);
    for (int i = 0; i < num_assets; i++)
      R[(size_t)j * num_assets + i] = returns[d * num_assets + i] + bandwidth * rng();
  }

  // The risk aversion is scaled by the largest ratio of return over CVaR among
  // the portfolios of a single asset (_scale_risk_aversion)
  const int tail = std::max(1, (int)std::lround((1.0 - confidence) * num_scen));
  double risk_aversion = -inf;
  std::vector<double> loss(num_scen);
  for (int i = 0; i < num_assets; i++) {
    for (int j = 0; j < num_scen; j++) loss[j] = -R[(size_t)j * num_assets + i];
    std::nth_element(loss.begin(), loss.begin() + tail - 1, loss.end(), std::greater<double>());
    double cvar = 0;
    for (int j = 0; j < tail; j++) cvar += loss[j] / tail;
    risk_aversion = std::max(risk_aversion, mean[i] / cvar);
  }

  // Variables: w (weights), cash, u (one per scenario), t, and the pairs w+, w-
  const int cash = num_assets, u = cash + 1, t = u + num_scen, pair = t + 1;
  const int n = pair + 2 * num_assets;

  lp_t lp;
  lp.c.assign(n, 0.0);
  lp.var_lb.assign(n, 0.0);
  lp.var_ub.assign(n, inf);
  for (int i = 0; i < num_assets; i++) {
    lp.c[i] = -mean[i];
    lp.var_lb[i] = i == 0 ? w0_min : w_min;
    lp.var_ub[i] = i == 0 ? w0_max : w_max;
  }
  lp.var_lb[cash] = c_min;
  lp.var_ub[cash] = c_max;
  lp.c[t] = risk_aversion;
  for (int j = 0; j < num_scen; j++)
    lp.c[u + j] = risk_aversion * (1.0 / num_scen / (1.0 - confidence));

  csr_t& A = lp.A;
  A.cols = n;
  A.offsets.push_back(0);
  auto add = [&](int col, double val) {
    A.indices.push_back(col);
    A.values.push_back(val);
  };
  auto end_row = [&](double lower, double upper) {
    A.offsets.push_back((int)A.indices.size());
    lp.con_lb.push_back(lower);
    lp.con_ub.push_back(upper);
    A.rows++;
  };

  // Budget: sum(w) + cash = 1
  for (int i = 0; i <= cash; i++) add(i, 1.0);
  end_row(1.0, 1.0);
  // Scenarios: R_j^T w + u_j + t >= 0
  for (int j = 0; j < num_scen; j++) {
    for (int i = 0; i < num_assets; i++) add(i, R[(size_t)j * num_assets + i]);
    add(u + j, 1.0);
    add(t, 1.0);
    end_row(0.0, inf);
  }
  // Decomposition: w - w+ + w- = 0
  for (int i = 0; i < num_assets; i++) {
    add(i, 1.0);
    add(pair + 2 * i, -1.0);
    add(pair + 2 * i + 1, 1.0);
    end_row(0.0, 0.0);
  }
  // Leverage: sum(w+ + w-) <= L_tar
  for (int i = 0; i < 2 * num_assets; i++) add(pair + i, 1.0);
  end_row(-inf, L_tar);

  lp.At = transpose(A);
  return lp;
}

#endif
