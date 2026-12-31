// Verify the rotated points against a double-precision reference.
// Rotating a point <repeat> times by an angle about a fixed axis is the same
// as rotating it once by <repeat * angle>, so the reference has a closed form.
#ifndef RODRIGUES_REFERENCE_H
#define RODRIGUES_REFERENCE_H

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

// Test the exponent bits, as compilers may assume that there are no NaNs or
// infinities and remove floating-point tests for them
inline bool is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// ax, ay, az: rotation axis
// in:         initial points
// out:        points after <repeat> rotations on a device
// stride:     number of floats per point (3 or 4)
inline bool verify(const int n, const int repeat, const float angle,
                   const float ax, const float ay, const float az,
                   const float *in, const float *out, const int stride)
{
  const double norm = sqrt((double)ax * ax + (double)ay * ay + (double)az * az);
  const double wx = ax / norm, wy = ay / norm, wz = az / norm;
  const double s = sin((double)angle * repeat);
  const double c = cos((double)angle * repeat);

  double max_error = 0;
  for (int i = 0; i < n; i++) {
    const float *p = in + (size_t)i * stride;
    const float *r = out + (size_t)i * stride;
    if (!is_finite(r[0]) || !is_finite(r[1]) || !is_finite(r[2])) {
      printf("Point %d is not finite\n", i);
      return false;
    }
    const double x = p[0], y = p[1], z = p[2];
    const double d = (wx * x + wy * y + wz * z) * (1 - c);
    // the kernels rotate by -angle: p * cos - (w x p) * sin + w * (w . p) * (1 - cos)
    const double ex = fabs(x * c - (wy * z - wz * y) * s + wx * d - r[0]);
    const double ey = fabs(y * c - (wz * x - wx * z) * s + wy * d - r[1]);
    const double ez = fabs(z * c - (wx * y - wy * x) * s + wz * d - r[2]);
    max_error = fmax(max_error, fmax(ex, fmax(ey, ez)));
  }

  // single-precision rounding errors accumulate with the number of rotations
  const double tolerance = 1e-5 + 1e-6 * repeat;
  printf("Maximum error: %e (tolerance %e)\n", max_error, tolerance);
  return max_error <= tolerance;
}

#endif
