// CPU reference for the AQLM 1x16 matrix-vector multiplication: each 16-bit
// code selects 8 consecutive weights of a row from the codebook of the row's
// partition.
#ifndef QUANT_AQLM_REFERENCE_H
#define QUANT_AQLM_REFERENCE_H

#include <math.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vector>

// Test the exponent bits, as compilers may assume that there are no NaNs or
// infinities and remove floating-point tests for them
inline bool is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// codes:    num_rows x (num_cols / 8)
// codebook: num_partitions x 65536 x 8; the rows are divided evenly
// input:    num_vecs x num_cols
// output:   num_vecs x num_rows, computed on a device
// to_float: conversion of a half-precision value on the host
template <typename Half, typename ToFloat>
bool verify(const short *codes, const Half *codebook, const Half *input,
            const Half *output, const int num_vecs, const int num_rows,
            const int num_cols, const int num_partitions, ToFloat to_float)
{
  const size_t partition_size = (size_t)65536 * 8;
  std::vector<float> cb(num_partitions * partition_size);
  for (size_t i = 0; i < cb.size(); i++) cb[i] = to_float(codebook[i]);

  const int num_codes = num_cols / 8;
  const int rows_per_partition = num_rows / num_partitions;
  std::vector<float> in(num_cols);
  double max_error = 0;

  for (int v = 0; v < num_vecs; v++) {
    for (int i = 0; i < num_cols; i++) in[i] = to_float(input[(size_t)v * num_cols + i]);

    for (int r = 0; r < num_rows; r++) {
      const float *partition = &cb[(r / rows_per_partition) * partition_size];
      const short *row = codes + (size_t)r * num_codes;
      double sum = 0;
      for (int k = 0; k < num_codes; k++) {
        const float *weight = partition + (size_t)(uint16_t)row[k] * 8;
        for (int j = 0; j < 8; j++) sum += (double)weight[j] * in[k * 8 + j];
      }
      const float result = to_float(output[(size_t)v * num_rows + r]);
      if (!is_finite(result)) {
        printf("Output %d of vector %d is not finite\n", r, v);
        return false;
      }
      max_error = fmax(max_error, fabs(result - sum) / fabs(sum));
    }
  }

  // the kernels multiply and store in half precision
  const double tolerance = 5e-3;
  printf("Maximum relative error: %e (tolerance %e)\n", max_error, tolerance);
  return max_error <= tolerance;
}

#endif
