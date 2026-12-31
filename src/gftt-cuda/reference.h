#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

inline int ref_reflect_idx(int i, int n) {
  if (i < 0) i = -i - 1;
  if (i >= n) i = 2 * n - i - 1;
  return i;
}

}  // namespace

inline void gftt_reference(
    const float* gradX,
    const float* gradY,
    float* values,
    int width,
    int height) {
  constexpr int kRadius = 3;
  constexpr float kGauss[7] = {
      0.00598f, 0.060626f, 0.241843f, 0.383103f, 0.241843f, 0.060626f, 0.00598f};

  const size_t n = static_cast<size_t>(width) * height;
  std::vector<float> h_xx(n), h_xy(n), h_yy(n);

  // Horizontal 7-tap Gaussian on (gx^2, gx*gy, gy^2)
  for (int y = 0; y < height; ++y) {
    const float* row_gx = gradX + static_cast<size_t>(y) * width;
    const float* row_gy = gradY + static_cast<size_t>(y) * width;
    float* dst_xx = h_xx.data() + static_cast<size_t>(y) * width;
    float* dst_xy = h_xy.data() + static_cast<size_t>(y) * width;
    float* dst_yy = h_yy.data() + static_cast<size_t>(y) * width;

    for (int x = 0; x < width; ++x) {
      float xx = 0.f, xy = 0.f, yy = 0.f;
      for (int k = -kRadius; k <= kRadius; ++k) {
        const int rx = ref_reflect_idx(x + k, width);
        const float gx = row_gx[rx];
        const float gy = row_gy[rx];
        const float w = kGauss[k + kRadius];
        xx += w * gx * gx;
        xy += w * gx * gy;
        yy += w * gy * gy;
      }
      dst_xx[x] = xx;
      dst_xy[x] = xy;
      dst_yy[x] = yy;
    }
  }

  // Vertical 7-tap Gaussian + Shi-Tomasi minimum eigenvalue score
  for (int y = 0; y < height; ++y) {
    float* dst = values + static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      float gxx = 0.f, gxy = 0.f, gyy = 0.f;
      for (int k = -kRadius; k <= kRadius; ++k) {
        const int ry = ref_reflect_idx(y + k, height);
        const size_t idx = static_cast<size_t>(ry) * width + x;
        const float w = kGauss[k + kRadius];
        gxx += w * h_xx[idx];
        gxy += w * h_xy[idx];
        gyy += w * h_yy[idx];
      }
      const float diff = gxx - gyy;
      const float disc = std::sqrt(diff * diff + 4.f * gxy * gxy);
      const float e_min = 0.5f * ((gxx + gyy) - disc);
      dst[x] = std::log(std::max(e_min, 0.f) + 1.f);
    }
  }
}

// Absolute error, or FLT_MAX when the result is NaN or infinite. The exponent is
// tested because a compiler may assume that there is no NaN.
inline float gftt_abs_error(float out, float ref) {
  uint32_t bits;
  std::memcpy(&bits, &out, sizeof(bits));
  return ((bits & 0x7f800000u) == 0x7f800000u) ? FLT_MAX : std::fabs(out - ref);
}
