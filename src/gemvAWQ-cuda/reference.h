#ifndef REFERENCE_H
#define REFERENCE_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// The kernel assumes a group size of 64, and rows interleaved by four
constexpr int REF_GROUP_SIZE = 64;

// Uniform random number in the range [lo, hi]
inline float rand_uniform(float lo, float hi)
{
  return lo + (hi - lo) * (rand() / (float)RAND_MAX);
}

// Generate random activations, packed 4-bit weights, scales and scaled zeros.
//
// A weight is dequantized as q * scale + zero, where q is in the range [0, 15]
// and zero = -scale * zero_point. The magnitudes are chosen to keep the
// outputs in the range of FP16.
template <typename half_t>
void init_data(half_t *inputs, uint32_t *weight, half_t *scales, half_t *zeros,
               const size_t in_size, const size_t weight_size, const size_t scales_size)
{
  srand(123);
  for (size_t i = 0; i < in_size; i++)
    inputs[i] = half_t(rand_uniform(-1.f, 1.f));

  for (size_t i = 0; i < weight_size; i++)
    weight[i] = ((uint32_t)rand() << 16) ^ (uint32_t)rand();

  for (size_t i = 0; i < scales_size; i++) {
    const float scale = rand_uniform(0.005f, 0.05f);
    const int zero_point = rand() % 16;
    scales[i] = half_t(scale);
    zeros[i] = half_t(-scale * zero_point);
  }
}

// Return the 4-bit weight at (row, col) of the packed weights with IC columns.
// The layout is the same as that produced by pack_intweight() in llm-awq:
// four rows are interleaved, and the weights in every 32 columns are shuffled.
inline uint32_t unpack_weight(const uint32_t *weight, const size_t IC,
                              const size_t row, const size_t col)
{
  const size_t chunk = col / 64 * 8 + row % 4 * 2 + col % 64 / 32;
  const size_t word = row / 4 * (IC / 2) + chunk * 4 + col % 8 / 2;
  const uint32_t nibble = col % 32 / 8 + col % 2 * 4;
  return (weight[word] >> (4 * nibble)) & 0xF;
}

// Compare the device results with the results computed on a host in FP64
//
// The kernel rounds each dequantized weight and each product to FP16 (a unit
// roundoff of 2^-11), and accumulates the products in FP32. As the rounding
// errors are independent, their sum scales with the root of the sum of the
// squared products. The factor 2^-9 is several standard deviations of the sum,
// but smaller than the contribution of a typical weight.
template <typename half_t, typename ToFloat>
bool verify(const half_t *inputs, const uint32_t *weight, const half_t *scales,
            const half_t *zeros, const half_t *outputs, const size_t IC,
            const size_t OC, ToFloat to_float)
{
  for (size_t r = 0; r < OC; r++) {
    double sum = 0, sum_sq = 0;
    for (size_t g = 0; g < IC / REF_GROUP_SIZE; g++) {
      const double scale = to_float(scales[g * OC + r]);
      const double zero = to_float(zeros[g * OC + r]);
      for (size_t c = g * REF_GROUP_SIZE; c < (g + 1) * REF_GROUP_SIZE; c++) {
        const double w = unpack_weight(weight, IC, r, c) * scale + zero;
        const double p = w * to_float(inputs[c]);
        sum += p;
        sum_sq += p * p;
      }
    }
    const double tol = std::ldexp(std::sqrt(sum_sq), -9) +
                       std::ldexp(std::fabs(sum), -11) + 1e-6;
    const double out = to_float(outputs[r]);
    // the negated comparison catches NaN
    if (!(std::fabs(out - sum) <= tol)) {
      printf("Mismatch at row %zu: expected %f, actual %f, tolerance %f\n",
             r, sum, out, tol);
      return false;
    }
  }
  return true;
}

#endif
