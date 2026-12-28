// Verify the potential and forces against a double-precision CPU reference.
// Include it after main.h, which defines the types.
#ifndef LAVAMD_REFERENCE_H
#define LAVAMD_REFERENCE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Test the exponent bits, as compilers may assume that there are no NaNs or
// infinities and remove floating-point tests for them
inline bool is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

inline bool verify(const box_str *box, const FOUR_VECTOR *rv, const fp *qv,
                   const FOUR_VECTOR *fv, const fp alpha, const long number_boxes)
{
  const double a2 = 2.0 * alpha * alpha;
  // check up to 1000 boxes spread over the space to limit the run time
  const long samples = number_boxes < 1000 ? number_boxes : 1000;
  double max_error = 0;

  for (long s = 0; s < samples; s++) {
    const long bx = samples == number_boxes ? s :
                    s == 0 ? 0 : s == 1 ? number_boxes - 1 :
                    (long)((uint64_t)s * 2654435761u % (uint64_t)number_boxes);
    for (int i = 0; i < NUMBER_PAR_PER_BOX; i++) {
      const FOUR_VECTOR *a = rv + box[bx].offset + i;
      const FOUR_VECTOR *f = fv + box[bx].offset + i;
      double sum[4] = {0, 0, 0, 0};  // v, x, y, z
      double mag[4] = {0, 0, 0, 0};  // sum of the magnitudes

      for (int k = 0; k <= box[bx].nn; k++) {
        const long nb = k == 0 ? bx : box[bx].nei[k - 1].number;
        for (int j = 0; j < NUMBER_PAR_PER_BOX; j++) {
          const FOUR_VECTOR *b = rv + box[nb].offset + j;
          const double q = qv[box[nb].offset + j];
          const double r2 = (double)a->v + b->v -
                            ((double)a->x * b->x + (double)a->y * b->y + (double)a->z * b->z);
          const double vij = exp(-a2 * r2);
          const double t[4] = {q * vij,
                               q * 2 * vij * ((double)a->x - b->x),
                               q * 2 * vij * ((double)a->y - b->y),
                               q * 2 * vij * ((double)a->z - b->z)};
          for (int c = 0; c < 4; c++) {
            sum[c] += t[c];
            mag[c] += fabs(t[c]);
          }
        }
      }

      const fp r[4] = {f->v, f->x, f->y, f->z};
      for (int c = 0; c < 4; c++) {
        if (!is_finite((float)r[c])) {
          printf("The result of particle %d in box %ld is not finite\n", i, bx);
          return false;
        }
        // the terms of a force may cancel, so scale the error by their magnitudes
        max_error = fmax(max_error, fabs(r[c] - sum[c]) / mag[c]);
      }
    }
  }

  const double tolerance = 1e-5;
  printf("Maximum relative error of %ld boxes: %e (tolerance %e)\n", samples, max_error, tolerance);
  return max_error <= tolerance;
}

#endif
