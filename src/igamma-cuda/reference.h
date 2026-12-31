// Inputs, CPU reference and verification shared by all programming models.
// The reference does not use the math in igamma.h: it sums the power series in
// long double for every x, and differentiates it numerically. The sample
// derivative uses quadrature in the upper tail, where 1 - P would cancel.

#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "igamma.h"

inline const char *function_name(int function) {
  const char *names[] = {"igamma", "igammac", "igamma_grad_a",
                         "igamma_sample_grad_a"};
  return names[function];
}

inline const char *layout_name(int layout) {
  const char *names[] = {"same shape", "scalar a", "scalar x", "broadcast"};
  return names[layout];
}

// a is [rows, 1, channels] and x is [1, columns, channels]. The output has at
// most n elements.
inline Shapes make_shapes(size_t n) {
  const size_t channels = n < 4 ? 1 : 4;
  size_t side = 1;
  while ((side + 1) * (side + 1) * channels <= n) side++;
  return {{1, 1, 1, 1, side, 1, channels},
          {1, 1, 1, 1, 1, side, channels},
          {1, 1, 1, 1, side, side, channels}};
}

inline size_t output_size(int layout, size_t n, const Shapes &shapes) {
  if (layout != BROADCAST) return n;
  size_t size = 1;
  for (size_t d : shapes.output) size *= d;
  return size;
}

// Special cases first, then a in [0.1, 100] and x / a in [exp(-2), exp(1.5)],
// both log-uniform, so that neighboring elements use different methods and
// iteration counts.
template <typename T>
void make_inputs(std::vector<T> &a, std::vector<T> &x) {
  const T inf = std::numeric_limits<T>::infinity();
  const T nan = std::numeric_limits<T>::quiet_NaN();
  const T special[][2] = {{2, 0},  {2, inf}, {0, 1},   {-1, 1}, {1, -1},
                          {nan, 1}, {1, nan}, {1, 1},  {5, 5},  {T(0.5), 1}};
  const size_t num_special = sizeof(special) / sizeof(special[0]);
  std::mt19937 gen(19937);
  for (size_t i = 0; i < a.size(); i++) {
    const double u = gen() / 4294967296.0;
    const double v = gen() / 4294967296.0;
    const double shape = 0.1 * std::pow(1000.0, u);
    a[i] = i < num_special ? special[i][0] : T(shape);
    x[i] = i < num_special ? special[i][1] : T(shape * std::exp(3.5 * v - 2.0));
  }
}

// P(a, x) = x^a exp(-x) / gamma(a + 1) * sum_k x^k / ((a + 1) ... (a + k)).
// All terms are positive, so nothing cancels.
inline long double reference_p(long double a, long double x) {
  long double term = 1, sum = 1;
  for (int k = 1; k < 100000; k++) {
    term *= x / (a + k);
    sum += term;
    if (k > x && term < sum * 1e-21L) break;
  }
  return sum * std::exp(a * std::log(x) - x - std::lgamma(a + 1));
}

// Five-point central difference
template <typename F>
long double differentiate(F f, long double a) {
  const long double h = 1e-5L * a;
  return (8 * (f(a + h) - f(a - h)) - (f(a + 2 * h) - f(a - 2 * h))) / (12 * h);
}

inline long double reference_grad(long double a, long double x) {
  return differentiate([x](long double s) { return reference_p(s, x); }, a);
}

// dx/da = -(dP/da) / (dP/dx). For large x, this is the integral over s > 0 of
// (1 + s / x)^(a - 1) exp(-s) (log(x + s) - digamma(a)), evaluated with the
// substitution s = exp(t - exp(-t)).
inline long double reference_sample_grad(long double a, long double x) {
  if (x <= 1 || x <= a) {
    const long double log_density = (a - 1) * std::log(x) - x - std::lgamma(a);
    return -reference_grad(a, x) / std::exp(log_density);
  }
  const long double digamma_a =
    differentiate([](long double s) { return std::lgamma(s); }, a);
  const long double h = 1.0L / 32;
  long double sum = 0;
  for (int k = -5 * 32; k <= 8 * 32; k++) {
    const long double t = k * h;
    const long double s = std::exp(t - std::exp(-t));
    sum += std::exp((a - 1) * std::log1p(s / x) - s) *
           (std::log(x + s) - digamma_a) * s * (1 + std::exp(-t));
  }
  return sum * h;
}

inline double reference(int function, double a, double x) {
  if (!(a > 0) || !(x >= 0)) return std::numeric_limits<double>::quiet_NaN();
  if (x == 0) return function == IGAMMAC ? 1 : 0;
  if (std::isinf(x)) {
    if (function == IGAMMA_SAMPLE_GRAD_A)
      return std::numeric_limits<double>::quiet_NaN();
    return function == IGAMMA ? 1 : 0;
  }
  if (function == IGAMMA) return reference_p(a, x);
  if (function == IGAMMAC) return 1 - reference_p(a, x);
  if (function == IGAMMA_GRAD_A) return reference_grad(a, x);
  return reference_sample_grad(a, x);
}

// Compare the first elements and up to about 4096 evenly spaced elements with
// the reference. The error is absolute for results below one and relative above.
// Returns true when all errors are within the tolerance.
template <typename T>
bool verify(int function, int layout, const Shapes &shapes,
            const std::vector<T> &a, const std::vector<T> &x,
            const std::vector<T> &output) {
  const double tolerance = sizeof(T) == sizeof(float) ? 1e-4 : 1e-10;
  const double log_max = std::log(sizeof(T) == sizeof(float) ? FLT_MAX : DBL_MAX);
  const size_t n = a.size();
  const size_t size = output_size(layout, n, shapes);
  // An odd stride visits all channels.
  const size_t stride = (size / 4096) | 1;
  double max_error = 0;
  bool ok = true;
  for (size_t i = 0; i < size; i += i < 64 ? 1 : stride) {
    size_t a_index = layout == SCALAR_A ? n - 1 : i;
    size_t x_index = layout == SCALAR_X ? n - 1 : i;
    if (layout == BROADCAST) broadcast_index(shapes, i, a_index, x_index);
    const double s = a[a_index], y = x[x_index];

    double expected = reference(function, s, y);
    if (function == IGAMMA_SAMPLE_GRAD_A && s > 0 && y > 0 && !std::isinf(y)) {
      // The kernels return zero when x^a exp(-x) / gamma(a) underflows.
      const double margin = s * std::log(y) - y - std::lgamma(s) + log_max;
      if (std::fabs(margin) < 1e-2) continue;
      if (margin < 0) expected = 0;
    }
    if (std::isnan(expected) || std::isnan(output[i])) {
      ok = ok && std::isnan(expected) && std::isnan(output[i]);
      continue;
    }
    const double error = std::fabs(output[i] - expected) /
                         std::max(1.0, std::fabs(expected));
    // Not std::max, which could drop a NaN
    if (!(error <= max_error)) max_error = error;
  }
  ok = ok && max_error <= tolerance;
  printf("%s (%s, %s): maximum error %e%s\n", function_name(function),
         sizeof(T) == sizeof(float) ? "float" : "double", layout_name(layout),
         max_error, ok ? "" : " (mismatch)");
  return ok;
}

template <typename T>
void report_time(int function, int layout, double nanoseconds, int repeat) {
  printf("Average execution time of %s (%s, %s): %f (us)\n",
         function_name(function), sizeof(T) == sizeof(float) ? "float" : "double",
         layout_name(layout), nanoseconds * 1e-3 / repeat);
}
