#ifndef REFERENCE_H
#define REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Values of one trial: the sums of theta and log(theta) computed by the device
// from the parameters a and b, and the parameters sampled next by the host
struct Trial {
  double a, b;
  double flat_sum, log_sum;
  double a_next, b_next;
};

// Derivatives of lgamma: recurrence up to x >= 10, then the asymptotic series
static double digamma(double x) {
  double r = 0;
  for (; x < 10; x += 1) r -= 1 / x;
  const double f = 1 / (x * x);
  return r + std::log(x) - 0.5 / x -
         f * (1.0/12 - f * (1.0/120 - f * (1.0/252 - f * (1.0/240 - f / 132))));
}

static double trigamma(double x) {
  double r = 0;
  for (; x < 10; x += 1) r += 1 / (x * x);
  const double f = 1 / (x * x);
  return r + 1 / x + 0.5 * f +
         f / x * (1.0/6 - f * (1.0/30 - f * (1.0/42 - f * (1.0/30 - f * 5 / 66))));
}

// Given a and b, theta[i] has the distribution Gamma(a + y[i], b + n[i]), so the
// mean and variance of both sums are known. The standardized sums of different
// trials are independent with mean 0 and variance 1.
static bool check_sums(const std::vector<Trial> &trials, const int *y, const float *n, int N)
{
  const int max_y = *std::max_element(y, y + N);
  std::vector<double> psi(max_y + 1), psi1(max_y + 1);
  double sum[2] = {0, 0}, sq[2] = {0, 0};
  size_t underflow = 0;
  for (const Trial &t : trials) {
    // When y[i] is 0 and a is small, theta[i] can underflow to 0 in single
    // precision. This is rare (about one trial in 100000): skip such a trial.
    if (t.log_sum == -INFINITY) { underflow++; continue; }
    for (int k = 0; k <= max_y; k++) {
      psi[k] = digamma(t.a + k);
      psi1[k] = trigamma(t.a + k);
    }
    double mean[2] = {0, 0}, var[2] = {0, 0};
    for (int i = 0; i < N; i++) {
      const double shape = t.a + y[i], rate = t.b + n[i];
      mean[0] += shape / rate;
      var[0] += shape / (rate * rate);
      mean[1] += psi[y[i]] - std::log(rate);
      var[1] += psi1[y[i]];
    }
    const double z[2] = {(t.flat_sum - mean[0]) / std::sqrt(var[0]),
                         (t.log_sum - mean[1]) / std::sqrt(var[1])};
    for (int j = 0; j < 2; j++) { sum[j] += z[j]; sq[j] += z[j] * z[j]; }
  }
  bool ok = underflow <= 1 + trials.size() / 10000;
  const double T = trials.size() - underflow;
  for (int j = 0; j < 2; j++) {
    const double m = sum[j] / T, v = sq[j] / T;
    // five standard errors
    ok = ok && std::fabs(m) <= 5 / std::sqrt(T) && std::fabs(v - 1) <= 5 * std::sqrt(2 / T);
    printf("standardized sum of %s: mean = %f, mean square = %f (expected 0 and 1)\n",
           j == 0 ? "theta" : "log(theta)", m, v);
  }
  return ok;
}

// Repeat the summation of the last trial on the host
static bool check_last_sum(const Trial &t, const float *theta, int N)
{
  double flat = 0, log = 0, log_abs = 0;
  for (int i = 0; i < N; i++) {
    const double l = std::log((double)theta[i]);
    flat += theta[i];
    log += l;
    log_abs += std::fabs(l);
  }
  const double flat_err = std::fabs(t.flat_sum - flat) / flat;
  const double log_err = std::fabs(t.log_sum - log) / log_abs;
  printf("relative error of the last sums: theta %e, log(theta) %e\n", flat_err, log_err);
  return flat_err <= 2e-6 && log_err <= 2e-6;
}

// Posterior mean and standard deviation of a, b and a/b by numerical integration.
// theta can be integrated out analytically:
//   log p(a, b) = N (a log b - lgamma(a))
//                 + sum_i [lgamma(a + y_i) - (a + y_i) log(b + n_i)]
// The integration window in (log a, log b) is narrowed around the peak.
static void posterior(const int *y, const float *n, int N, double mean[3], double sd[3])
{
  const int G = 200;
  double lo[2] = {std::log(1e-4), std::log(1e-4)}, hi[2] = {std::log(1e4), std::log(1e4)};
  std::vector<double> fa(G + 1), s0(G + 1), s1(G + 1), lp((G + 1) * (G + 1));
  for (int pass = 0; pass < 6; pass++) {
    const double ha = (hi[0] - lo[0]) / G, hb = (hi[1] - lo[1]) / G;
    for (int g = 0; g <= G; g++) {
      const double a = std::exp(lo[0] + g * ha), b = std::exp(lo[1] + g * hb);
      fa[g] = -N * std::lgamma(a);
      s0[g] = s1[g] = 0;
      for (int i = 0; i < N; i++) {
        const double l = std::log(b + n[i]);
        fa[g] += std::lgamma(a + y[i]);
        s0[g] += l;
        s1[g] += y[i] * l;
      }
    }
    double peak = -INFINITY;
    for (int g = 0; g <= G; g++)
      for (int h = 0; h <= G; h++) {
        const double la = lo[0] + g * ha, lb = lo[1] + h * hb, a = std::exp(la);
        // la + lb is the Jacobian of the logarithmic coordinates
        const double v = N * a * lb + fa[g] - a * s0[h] - s1[h] + la + lb;
        lp[g * (G + 1) + h] = v;
        peak = std::max(peak, v);
      }
    int first[2] = {G, G}, last[2] = {0, 0};
    double w = 0, m[3] = {0, 0, 0}, q[3] = {0, 0, 0};
    for (int g = 0; g <= G; g++)
      for (int h = 0; h <= G; h++) {
        const double d = lp[g * (G + 1) + h] - peak;
        if (d < -40) continue;
        first[0] = std::min(first[0], g); last[0] = std::max(last[0], g);
        first[1] = std::min(first[1], h); last[1] = std::max(last[1], h);
        const double p = std::exp(d);
        const double a = std::exp(lo[0] + g * ha), b = std::exp(lo[1] + h * hb);
        const double x[3] = {a, b, a / b};
        w += p;
        for (int j = 0; j < 3; j++) { m[j] += p * x[j]; q[j] += p * x[j] * x[j]; }
      }
    for (int j = 0; j < 3; j++) {
      mean[j] = m[j] / w;
      sd[j] = std::sqrt(q[j] / w - mean[j] * mean[j]);
    }
    const double la = lo[0], lb = lo[1];
    lo[0] = la + (first[0] - 2) * ha; hi[0] = la + (last[0] + 2) * ha;
    lo[1] = lb + (first[1] - 2) * hb; hi[1] = lb + (last[1] + 2) * hb;
  }
}

// theta holds the values of the last trial
static bool verify(const std::vector<Trial> &trials, const float *theta,
                   const int *y, const float *n, int N)
{
  if (trials.empty()) { printf("FAIL\n"); return false; }
  bool ok = check_last_sum(trials.back(), theta, N);
  ok = check_sums(trials, y, n, N) && ok;

  // The chain starts far from the posterior, so skip the first fifth of it. This
  // is not enough in a short run, for which only the checks above are made.
  if (trials.size() < 5000) {
    printf("The posterior means are only compared for 5000 or more trials\n");
  } else {
    const size_t burn_in = trials.size() / 5;
    const double samples = trials.size() - burn_in;
    double avg[3] = {0, 0, 0}, mean[3], sd[3];
    for (size_t i = burn_in; i < trials.size(); i++) {
      avg[0] += trials[i].a_next / samples;
      avg[1] += trials[i].b_next / samples;
      avg[2] += trials[i].a_next / trials[i].b_next / samples;
    }
    posterior(y, n, N, mean, sd);
    // Successive samples are strongly correlated: a and b drift together, while
    // their ratio changes quickly. The standard error of the average, measured
    // with 288 independent chains, is about 25 sd / sqrt(samples) for a and b and
    // 4 sd / sqrt(samples) for a/b. Allow six standard errors.
    const char *name[3] = {"a", "b", "a/b"};
    const double correlation[3] = {25, 25, 4};
    for (int j = 0; j < 3; j++) {
      const double tol = 6 * correlation[j] * sd[j] / std::sqrt(samples);
      ok = ok && std::fabs(avg[j] - mean[j]) <= tol;
      printf("%s = %f (avg after burn-in), posterior mean = %f, tolerance = %f\n",
             name[j], avg[j], mean[j], tol);
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

#endif
