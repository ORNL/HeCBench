/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Adapted for HeCBench from MindSpore's igamma_impl.cu. Changes: the math is
 * shared by the CUDA, HIP, SYCL and OpenMP versions, the kernels are templates
 * of the function, the sample-derivative mode has a kernel, P(a, inf) is 1, not
 * NaN, and invalid a gives NaN for x = 0 too.
 */

#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define IGAMMA_FN __host__ __device__ inline
#else
#define IGAMMA_FN inline
#endif

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
namespace igamma_math = sycl;
#else
namespace igamma_math = std;
#endif

// P(a, x), Q(a, x) = 1 - P(a, x), dP(a, x)/da, and dx/da at constant P(a, x).
// The last one is the derivative of a gamma(a, 1) sample x with respect to a.
enum Function { IGAMMA, IGAMMAC, IGAMMA_GRAD_A, IGAMMA_SAMPLE_GRAD_A };

enum Mode { VALUE, DERIVATIVE, SAMPLE_DERIVATIVE };

// How the inputs map to the output
enum Layout { SAME_SHAPE, SCALAR_A, SCALAR_X, BROADCAST };

#define MAX_DIMS 7

// Input dimensions are 1 or equal to the output dimension.
struct Shapes {
  size_t a[MAX_DIMS];
  size_t x[MAX_DIMS];
  size_t output[MAX_DIMS];
};

#if defined(_OPENMP)
#pragma omp declare target
#endif

// Map a position in the output to the positions in the inputs
IGAMMA_FN void broadcast_index(const Shapes &shapes, size_t position,
                               size_t &a_index, size_t &x_index) {
  size_t a_stride = 1, x_stride = 1;
  a_index = x_index = 0;
  for (int d = MAX_DIMS - 1; d >= 0; d--) {
    const size_t coordinate = position % shapes.output[d];
    position /= shapes.output[d];
    if (shapes.a[d] != 1) a_index += coordinate * a_stride;
    if (shapes.x[d] != 1) x_index += coordinate * x_stride;
    a_stride *= shapes.a[d];
    x_stride *= shapes.x[d];
  }
}

// std::numeric_limits is not callable from CUDA device code.
template <typename T>
IGAMMA_FN T epsilon() {
  return sizeof(T) == sizeof(float) ? T(FLT_EPSILON) : T(DBL_EPSILON);
}

// log(largest finite value)
template <typename T>
IGAMMA_FN T log_max() {
  return sizeof(T) == sizeof(float) ? T(88.72283905206835)
                                    : T(709.782712893384);
}

// Maximum number of series or continued fraction terms
template <typename T, Mode mode>
IGAMMA_FN int num_iterations() {
  if (mode == VALUE) return 2000;
  return sizeof(T) == sizeof(float) ? 200 : 500;
}

// x^a * exp(-x) / gamma(a)
template <typename T>
IGAMMA_FN T igamma_term(T a, T x) {
  const T logax = a * igamma_math::log(x) - x - igamma_math::lgamma(a);
  if (logax < -log_max<T>() || igamma_math::isnan(logax)) return T(0);
  return igamma_math::exp(logax);
}

// Asymptotic tail of digamma for s >= 10
IGAMMA_FN float digamma_poly(float s) {
  if (s >= 1.0e8f) return 0.0f;
  const float z = 1.0f / (s * s);
  float p = -4.16666666666666666667E-3f;
  p = p * z + 3.96825396825396825397E-3f;
  p = p * z - 8.33333333333333333333E-3f;
  p = p * z + 8.33333333333333333333E-2f;
  return z * p;
}

IGAMMA_FN double digamma_poly(double s) {
  if (s >= 1.0e17) return 0.0;
  const double z = 1.0 / (s * s);
  double p = 8.33333333333333333333E-2;
  p = p * z - 2.10927960927960927961E-2;
  p = p * z + 7.57575757575757575758E-3;
  p = p * z - 4.16666666666666666667E-3;
  p = p * z + 3.96825396825396825397E-3;
  p = p * z - 8.33333333333333333333E-3;
  p = p * z + 8.33333333333333333333E-2;
  return z * p;
}

// The callers pass positive arguments only, so no reflection is needed.
template <typename T>
IGAMMA_FN T digamma(T x) {
  T s = x;
  T w = T(0);
  while (s < T(10)) {
    w += T(1) / s;
    s += T(1);
  }
  return igamma_math::log(s) - T(0.5) / s - digamma_poly(s) - w;
}

// Q(a, x), dQ(a, x)/da or -dx/da by continued fraction, for x >= 1 and x >= a
template <typename T, Mode mode>
IGAMMA_FN T igammac_fraction(T a, T x) {
  const T machep = epsilon<T>() / 2;
  // The rescaling thresholds differ between float and double upstream.
  const T biginv = sizeof(T) == sizeof(float) ? machep : epsilon<T>();
  const T big = T(1) / biginv;

  if (igamma_math::isinf(x)) return mode == SAMPLE_DERIVATIVE ? T(NAN) : T(0);

  const T ax = igamma_term(a, x);
  // The function and its derivative vanish here. Upstream also returns zero for
  // the sample derivative, although its limit is not zero.
  if (ax == T(0)) return T(0);

  T y = T(1) - a;
  T z = x + y + T(1);
  T c = T(0);
  T pkm2 = T(1);
  T qkm2 = x;
  T pkm1 = x + T(1);
  T qkm1 = z * x;
  T ans = pkm1 / qkm1;

  T dpkm2_da = T(0);
  T dqkm2_da = T(0);
  T dpkm1_da = T(0);
  T dqkm1_da = -x;
  T dans_da = (dpkm1_da - ans * dqkm1_da) / qkm1;

  for (int i = 0; i < num_iterations<T, mode>(); i++) {
    c += T(1);
    y += T(1);
    z += T(2);

    const T yc = y * c;
    const T pk = pkm1 * z - pkm2 * yc;
    const T qk = qkm1 * z - qkm2 * yc;

    const T dpk_da = dpkm1_da * z - pkm1 - dpkm2_da * yc + pkm2 * c;
    const T dqk_da = dqkm1_da * z - qkm1 - dqkm2_da * yc + qkm2 * c;

    if (qk != T(0)) {
      const T ans_prev = ans;
      ans = pk / qk;

      const T dans_da_prev = dans_da;
      dans_da = (dpk_da - ans * dqk_da) / qk;

      if (mode == VALUE) {
        if (igamma_math::fabs(ans_prev - ans) <= machep * igamma_math::fabs(ans))
          break;
      } else {
        if (igamma_math::fabs(dans_da - dans_da_prev) <= machep)
          break;
      }
    }

    pkm2 = pkm1;
    pkm1 = pk;
    qkm2 = qkm1;
    qkm1 = qk;

    dpkm2_da = dpkm1_da;
    dpkm1_da = dpk_da;
    dqkm2_da = dqkm1_da;
    dqkm1_da = dqk_da;

    // Rescale to avoid overflow
    if (igamma_math::fabs(pk) > big) {
      pkm2 *= biginv;
      pkm1 *= biginv;
      qkm2 *= biginv;
      qkm1 *= biginv;

      dpkm2_da *= biginv;
      dpkm1_da *= biginv;
      dqkm2_da *= biginv;
      dqkm1_da *= biginv;
    }
  }

  if (mode == VALUE) return ans * ax;
  const T dlogax_da = igamma_math::log(x) - digamma(a);
  if (mode == SAMPLE_DERIVATIVE) return -(dans_da + ans * dlogax_da) * x;
  return ans * (ax * dlogax_da) + dans_da * ax;
}

// P(a, x), dP(a, x)/da or dx/da by power series, for x <= 1 or x <= a
template <typename T, Mode mode>
IGAMMA_FN T igamma_series(T a, T x) {
  const T machep = epsilon<T>() / 2;

  T ax = igamma_term(a, x);
  // The function and its derivative vanish here. Upstream also returns zero for
  // the sample derivative, although its limit is not zero.
  if (ax == T(0)) return T(0);
  ax /= a;

  T r = a;
  T c = T(1);
  T ans = T(1);
  T dc_da = T(0);
  T dans_da = T(0);

  for (int i = 0; i < num_iterations<T, mode>(); i++) {
    r += T(1);
    const T term = x / r;
    const T dterm_da = -x / (r * r);
    dc_da = term * dc_da + dterm_da * c;
    dans_da += dc_da;
    c *= term;
    ans += c;

    if (mode == VALUE) {
      if (c <= machep * ans) break;
    } else {
      if (igamma_math::fabs(dc_da) <= machep * igamma_math::fabs(dans_da))
        break;
    }
  }

  if (mode == VALUE) return ans * ax;
  const T dlogax_da = igamma_math::log(x) - digamma(a + T(1));
  if (mode == SAMPLE_DERIVATIVE) return -(dans_da + ans * dlogax_da) * x / a;
  return ans * (ax * dlogax_da) + dans_da * ax;
}

template <typename T, Function function>
IGAMMA_FN T evaluate(T a, T x) {
  // The domain is a > 0 and x >= 0. NaNs propagate.
  if (igamma_math::isnan(a) || igamma_math::isnan(x) || x < T(0) || a <= T(0))
    return T(NAN);
  if (x == T(0)) return function == IGAMMAC ? T(1) : T(0);

  // As upstream, igammac also uses the fraction at the boundaries.
  const bool use_fraction = function == IGAMMAC ? x >= T(1) && x >= a
                                                : x > T(1) && x > a;
  if (function == IGAMMA_GRAD_A)
    return use_fraction ? -igammac_fraction<T, DERIVATIVE>(a, x)
                        : igamma_series<T, DERIVATIVE>(a, x);
  if (function == IGAMMA_SAMPLE_GRAD_A)
    return use_fraction ? -igammac_fraction<T, SAMPLE_DERIVATIVE>(a, x)
                        : igamma_series<T, SAMPLE_DERIVATIVE>(a, x);

  // Each method gives one of P and Q; the other is its complement.
  const T value = use_fraction ? igammac_fraction<T, VALUE>(a, x)
                               : igamma_series<T, VALUE>(a, x);
  return use_fraction == (function == IGAMMAC) ? value : T(1) - value;
}

#if defined(_OPENMP)
#pragma omp end declare target
#endif
