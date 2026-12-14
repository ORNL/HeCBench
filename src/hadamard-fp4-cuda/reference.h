// Shared by hadamard-fp4-cuda, hadamard-fp4-hip and hadamard-fp4-sycl.
//
// The MXFP4 arithmetic that the kernels and the host reference have in common
// (E8M0 scale, E2M1 rounding, bf16 conversion) and the host reference itself:
// the Walsh-Hadamard butterflies applied in the order the kernels use, so the
// float result is bit-identical to the kernel's, followed by the MXFP4
// quantization. self_test() checks the shared pieces against definitions that
// do not use the kernels' layout.
//

#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>
#include <algorithm>
#include <random>
#include <vector>

#if defined(__CUDACC__) || defined(__HIP__)
#define HF4_HD __host__ __device__
#define HF4_INLINE __forceinline__
#else
#define HF4_HD
#define HF4_INLINE inline
#endif

static constexpr int MX_GROUP = 32;      // elements per E8M0 scale
static constexpr float FP4_MAX = 6.0f;   // largest E2M1 magnitude

HF4_HD HF4_INLINE uint32_t float_as_uint(float f) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(f);
#else
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
#endif
}
HF4_HD HF4_INLINE float uint_as_float(uint32_t u) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

// ---------------------------------------------------------------------------
// bf16 input format, kept as raw storage so host and device share one conversion
// ---------------------------------------------------------------------------
struct BF16 {
  static HF4_HD HF4_INLINE float to_f(uint16_t h) {
    return uint_as_float(static_cast<uint32_t>(h) << 16);
  }
  // round to nearest even, finite inputs only
  static HF4_HD HF4_INLINE uint16_t from_f(float f) {
    uint32_t u = float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  }
  static const char* name() { return "bf16"; }
};

// ---------------------------------------------------------------------------
// MXFP4 arithmetic shared by the kernel and the host reference
// ---------------------------------------------------------------------------

// elements per lane
template <int DIM>
HF4_HD constexpr int elems_per_lane() { return DIM == 1024 ? 32 : 16; }

// 1 / sqrt(dim), rounded to float
template <int DIM>
HF4_HD constexpr float rotate_dim_rsqrt() {
  static_assert(DIM == 128 || DIM == 256 || DIM == 512 || DIM == 1024,
                "unsupported rotation dimension");
  return DIM == 128 ? 0.08838834764831845f
       : DIM == 256 ? 0.0625f
       : DIM == 512 ? 0.04419417382415922f
                    : 0.03125f;
}

// The smallest e such that 2^(e-127) >= x, taken from the float bits of x
// (a mantissa other than zero rounds the exponent up). Inf and NaN map to 255.
HF4_HD HF4_INLINE uint8_t ceil_pow2_e8m0(float x) {
  const uint32_t u = float_as_uint(x);
  uint32_t e = (u >> 23) & 0xffu;
  if (e == 0xffu) return static_cast<uint8_t>(e);
  if (u & 0x7fffffu) e += 1;
  return static_cast<uint8_t>(e);
}

// E8M0 scale for a group whose largest magnitude is `amax`. The floor keeps
// an all-zero group away from the denormal range, where the exponent is 0.
HF4_HD HF4_INLINE uint8_t group_scale_e8m0(float amax) {
  const float eps_amax = FP4_MAX * uint_as_float(0x00800000u);
  const float inv_fp4_max = 1.0f / FP4_MAX;
  amax = amax > eps_amax ? amax : eps_amax;
  return ceil_pow2_e8m0(amax * inv_fp4_max);
}

// 2^(127 - e): the multiplier that divides by the group scale 2^(e-127).
// e is in [1, 254] for finite data; 2^-127 is a denormal bit pattern.
HF4_HD HF4_INLINE float e8m0_inverse(uint8_t e) {
  return uint_as_float(e < 254 ? static_cast<uint32_t>(254 - e) << 23 : 0x00400000u);
}

HF4_HD HF4_INLINE float e8m0_to_float(uint8_t e) {
  return uint_as_float(static_cast<uint32_t>(e) << 23);
}

// E2M1 code (sign in bit 3, then 2 exponent bits and 1 mantissa bit) of the
// nearest representable value {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even code.
// |y| <= 6 by construction of the group scale.
HF4_HD HF4_INLINE uint8_t e2m1_encode(float y) {
  const float a = uint_as_float(float_as_uint(y) & 0x7fffffffu);
  const int code = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) +
                   (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
  return static_cast<uint8_t>(code | ((float_as_uint(y) >> 31) << 3));
}

static const float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

static float e2m1_decode(uint8_t nibble) {
  const float v = kE2M1[nibble & 7];
  return (nibble & 8) ? -v : v;
}

// ---------------------------------------------------------------------------
// Host reference. The butterflies are applied in the order the kernel uses
// (distance 1, 2, 4, ... dim / 2), one add or subtract per element and stage,
// so the float result is bit-identical to the kernel's.
// ---------------------------------------------------------------------------
template <int DIM>
static void hadamard_rows_ref(const float* x, float* y) {
  for (int i = 0; i < DIM; i++) y[i] = x[i];
  for (int h = 1; h < DIM; h <<= 1)
    for (int i = 0; i < DIM; i += 2 * h)
      for (int j = i; j < i + h; j++) {
        const float a = y[j], b = y[j + h];
        y[j] = a + b;
        y[j + h] = a - b;
      }
  for (int i = 0; i < DIM; i++) y[i] *= rotate_dim_rsqrt<DIM>();
}

template <int DIM>
static void reference_row(const float* x, float* rotated, uint8_t* scale_out,
                          uint8_t* packed_out) {
  hadamard_rows_ref<DIM>(x, rotated);
  for (int g = 0; g < DIM / MX_GROUP; g++) {
    float amax = 0.f;
    for (int i = 0; i < MX_GROUP; i++)
      amax = fmaxf(amax, fabsf(rotated[g * MX_GROUP + i]));
    const uint8_t e = group_scale_e8m0(amax);
    const float inv = e8m0_inverse(e);
    scale_out[g] = e;
    for (int i = 0; i < MX_GROUP; i += 2) {
      const int k = g * MX_GROUP + i;
      packed_out[k / 2] = static_cast<uint8_t>(
          e2m1_encode(rotated[k] * inv) | (e2m1_encode(rotated[k + 1] * inv) << 4));
    }
  }
}

static void reference_row_dim(int dim, const float* x, float* rotated,
                              uint8_t* scale_out, uint8_t* packed_out) {
  switch (dim) {
    case 128:  reference_row<128>(x, rotated, scale_out, packed_out); break;
    case 256:  reference_row<256>(x, rotated, scale_out, packed_out); break;
    case 512:  reference_row<512>(x, rotated, scale_out, packed_out); break;
    case 1024: reference_row<1024>(x, rotated, scale_out, packed_out); break;
  }
}

// ---------------------------------------------------------------------------
// Self tests of the pieces the reference shares with the kernel
// ---------------------------------------------------------------------------
static bool self_test() {
  bool ok = true;

  // E2M1 rounding, including every tie (they round to the even code)
  struct { float in; uint8_t code; } cases[] = {
    {0.f, 0}, {0.25f, 0}, {0.2500001f, 1}, {0.5f, 1}, {0.75f, 2}, {1.f, 2},
    {1.25f, 2}, {1.26f, 3}, {1.5f, 3}, {1.75f, 4}, {2.f, 4}, {2.5f, 4},
    {2.6f, 5}, {3.f, 5}, {3.5f, 6}, {4.f, 6}, {5.f, 6}, {5.1f, 7}, {6.f, 7},
    {-0.f, 8}, {-1.75f, 0xc}, {-6.f, 0xf}, {-0.3f, 9}};
  for (auto& c : cases)
    if (e2m1_encode(c.in) != c.code) {
      fprintf(stderr, "self-test: e2m1_encode(%g) = %u, expected %u\n", c.in,
              e2m1_encode(c.in), c.code);
      ok = false;
    }
  // the chosen value is a nearest one everywhere in [-6, 6]
  for (int k = -6144; k <= 6144; k++) {
    const float y = k / 1024.f;
    float best = 1e9f;
    for (int c = 0; c < 16; c++) best = fminf(best, fabsf(y - e2m1_decode(c)));
    const float got = fabsf(y - e2m1_decode(e2m1_encode(y)));
    if (got > best) {
      fprintf(stderr, "self-test: e2m1_encode(%g) is not a nearest value\n", y);
      ok = false;
      break;
    }
  }

  // E8M0: 2^(e-127) >= absmax / 6, and the next smaller power of two is not
  const float amaxes[] = {1e-30f, 0.001f, 0.5f, 1.f, 3.f, 6.f, 6.0001f, 12.f, 100.f, 3e4f};
  for (float a : amaxes) {
    const uint8_t e = group_scale_e8m0(a);
    const float s = e8m0_to_float(e);
    const bool floored = a < 1e-20f;   // the floor decides tiny values
    if (!floored && (s * FP4_MAX < a * 0.999999f || s * 0.5f * FP4_MAX >= a * 1.000001f)) {
      fprintf(stderr, "self-test: scale for absmax %g is 2^%d\n", a, (int)e - 127);
      ok = false;
    }
    if (e8m0_inverse(e) * s != 1.0f) {
      fprintf(stderr, "self-test: inverse scale for e=%u is wrong\n", e);
      ok = false;
    }
  }

  // the butterfly order matches the textbook definition H[i][j] = (-1)^popcount(i&j)
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  const int dims[] = {128, 256, 512, 1024};
  for (int dim : dims) {
    std::vector<float> x(dim), y(dim);
    std::vector<uint8_t> s(dim / MX_GROUP), p(dim / 2);
    for (auto& v : x) v = dist(gen);
    reference_row_dim(dim, x.data(), y.data(), s.data(), p.data());
    double maxerr = 0, maxabs = 0;
    for (int i = 0; i < dim; i++) {
      double acc = 0;
      for (int j = 0; j < dim; j++)
        acc += (__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) * x[j];
      acc /= sqrt(static_cast<double>(dim));
      maxerr = fmax(maxerr, fabs(acc - y[i]));
      maxabs = fmax(maxabs, fabs(acc));
    }
    if (maxerr > 1e-5 * maxabs + 1e-6) {
      fprintf(stderr, "self-test: dim %d transform differs from H x / sqrt(dim): %g\n",
              dim, maxerr);
      ok = false;
    }
  }
  return ok;
}

// ---------------------------------------------------------------------------
// Test data and checking, chunk by chunk, so that the host only holds
// CHUNK_ROWS rows however large the tensor is. A chunk is made from its index
// alone, so it can be generated again whenever it is needed.
// ---------------------------------------------------------------------------
static constexpr int64_t CHUNK_ROWS = 1 << 14;

// Activations: mostly N(0,1) with rare large outliers, the case the rotation
// is meant for. They are rounded to the 16-bit format first and the reference
// starts from the rounded values.
template <class Fmt>
static void make_input_chunk(int64_t chunk, int64_t nrows, int dim, uint16_t* h_in, float* h_x) {
  std::mt19937 gen(static_cast<uint32_t>(123 + chunk));
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  for (int64_t i = 0; i < nrows * dim; i++) {
    float v = normal(gen);
    if (uni(gen) < 0.002f) v *= 20.f;
    h_in[i] = Fmt::from_f(v);
    h_x[i] = Fmt::to_f(h_in[i]);
  }
}

static void reference_rows(int dim, int64_t nrows, const float* x, float* rotated,
                           uint8_t* scale_out, uint8_t* packed_out) {
  for (int64_t r = 0; r < nrows; r++)
    reference_row_dim(dim, &x[r * dim], &rotated[r * dim], &scale_out[r * (dim / MX_GROUP)],
                      &packed_out[r * dim / 2]);
}

// Compares kernel output with the reference: scales and packed bytes must be
// identical, and every dequantized value must be within a bound of the rotated
// value. The counts of the mismatches are added to bad_*.
static void check_rows(int dim, int64_t nrows, const uint8_t* out, const uint8_t* scale,
                       const uint8_t* ref_out, const uint8_t* ref_scale, const float* ref_rot,
                       int64_t& bad_scale, int64_t& bad_data, int64_t& bad_bound) {
  const int64_t n = nrows * dim;
  for (int64_t i = 0; i < n / MX_GROUP; i++) bad_scale += (scale[i] != ref_scale[i]);
  for (int64_t i = 0; i < n / 2; i++) bad_data += (out[i] != ref_out[i]);
  for (int64_t i = 0; i < n; i++) {
    const uint8_t nib = (out[i / 2] >> ((i & 1) * 4)) & 0xf;
    const float s = e8m0_to_float(scale[i / MX_GROUP]);
    // a nearest E2M1 value is at most one scale step (the 4 -> 6 gap) away
    if (fabsf(e2m1_decode(nib) * s - ref_rot[i]) > s * 1.0001f) bad_bound++;
  }
}
