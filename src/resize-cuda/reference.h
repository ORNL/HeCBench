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
            const int num_channels, const float fx, const float fy,
            const bool bilinear)
{
  const size_t in_image_size = (size_t)in_height * in_width;
  const size_t out_image_size = (size_t)out_height * out_width;
  size_t errors = 0;

  for (int c = 0; c < num_channels; c++) {
    const T *in = input + c * in_image_size;
    const T *out = output + c * out_image_size;

    for (int y = 0; y < out_height; y++) {
      for (int x = 0; x < out_width; x++) {
        T expected;
        if (bilinear) {
          const float px = std::max((x + 0.5f) * fx - 0.5f, 0.0f);
          const float py = std::max((y + 0.5f) * fy - 0.5f, 0.0f);
          const int x0 = (int)px, x1 = std::min(x0 + 1, in_width - 1);
          const int y0 = std::min((int)py, in_height - 1);
          const int y1 = std::min((int)py + 1, in_height - 1);
          // as in the kernels, the weights are converted to the pixel type
          const T wx = T(px - x0), wy = T(py - (int)py);
          const T v00 = in[(size_t)y0 * in_width + x0], v01 = in[(size_t)y0 * in_width + x1];
          const T v10 = in[(size_t)y1 * in_width + x0], v11 = in[(size_t)y1 * in_width + x1];
          expected = v00 + wy * T(v10 - v00) + wx * T(v01 - v00) +
                     wy * wx * T(v11 - v01 - v10 + v00);
        } else {
          const int px = std::min((int)lroundf((x + 0.5f) * fx), in_width - 1);
          const int py = std::min((int)lroundf((y + 0.5f) * fy), in_height - 1);
          expected = in[(size_t)py * in_width + px];
        }
        if (out[(size_t)y * out_width + x] != expected) errors++;
      }
    }
  }

  if (errors) printf("%zu of %zu pixels are wrong\n", errors, num_channels * out_image_size);
  return errors == 0;
}

#endif
