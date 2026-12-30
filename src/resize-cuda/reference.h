// CPU reference for the resize kernels with half-pixel centers.
#ifndef RESIZE_REFERENCE_H
#define RESIZE_REFERENCE_H

#include <math.h>
#include <stdio.h>
#include <stddef.h>
#include <algorithm>

// return true when all output pixels match the reference
template <class T>
bool verify(const T *input, const T *output,
            const int in_width, const int in_height,
            const int out_width, const int out_height,
            const int num_channels, const bool bilinear)
{
  // the same single-precision scales as in the kernels
  const float fx = (float)in_width / out_width;
  const float fy = (float)in_height / out_height;
  const size_t in_image_size = (size_t)in_height * in_width;
  const size_t out_image_size = (size_t)out_height * out_width;
  size_t errors = 0;

  // single-precision coordinates are off by a few ulps of the image extent and
  // the pixel values are at most 12
  const double margin = 12 * 8 * 6e-8 * std::max(in_width, in_height);

  for (int c = 0; c < num_channels; c++) {
    const T *in = input + c * in_image_size;
    const T *out = output + c * out_image_size;

    for (int y = 0; y < out_height; y++) {
      for (int x = 0; x < out_width; x++) {
        const T result = out[(size_t)y * out_width + x];
        if (bilinear) {
          const double px = std::max((x + 0.5) * in_width / out_width - 0.5, 0.0);
          const double py = std::max((y + 0.5) * in_height / out_height - 0.5, 0.0);
          const int x0 = std::min((int)px, in_width - 1), x1 = std::min(x0 + 1, in_width - 1);
          const int y0 = std::min((int)py, in_height - 1), y1 = std::min(y0 + 1, in_height - 1);
          const double wx = px - x0, wy = py - y0;
          const double v00 = in[(size_t)y0 * in_width + x0], v01 = in[(size_t)y0 * in_width + x1];
          const double v10 = in[(size_t)y1 * in_width + x0], v11 = in[(size_t)y1 * in_width + x1];
          const double top = v00 + wx * (v01 - v00), bottom = v10 + wx * (v11 - v10);
          const double expected = top + wy * (bottom - top);
          // The result is the nearest integer. The margin allows either
          // neighbor when rounding errors in the coordinates decide a tie.
          if (!(fabs((double)result - expected) <= 0.5 + margin)) errors++;
        } else {
          const int px = std::min((int)lroundf((x + 0.5f) * fx), in_width - 1);
          const int py = std::min((int)lroundf((y + 0.5f) * fy), in_height - 1);
          if (result != in[(size_t)py * in_width + px]) errors++;
        }
      }
    }
  }

  if (errors) printf("%zu of %zu pixels are wrong\n", errors, num_channels * out_image_size);
  return errors == 0;
}

#endif
