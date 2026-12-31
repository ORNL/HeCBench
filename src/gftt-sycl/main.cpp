#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <sycl/sycl.hpp>
#include "reference.h"

namespace {

constexpr float kW0 = 0.383103f;  // tap  0
constexpr float kW1 = 0.241843f;  // taps +-1
constexpr float kW2 = 0.060626f;  // taps +-2
constexpr float kW3 = 0.005980f;  // taps +-3

constexpr int kBlockH = 8;        // 256 work-items/work-group
constexpr int kRowsPerThread = 3; // 64 x 24 output tile per work-group

inline int reflect_idx(int i, int n) {
  if (i < 0) i = -i - 1;
  if (i >= n) i = 2 * n - i - 1;
  return sycl::max(0, sycl::min(i, n - 1));
}

inline float gftt_measure(float gxx, float gxy, float gyy) {
  const float diff = gxx - gyy;
  const float disc = sycl::sqrt(sycl::fma(diff, diff, 4.f * gxy * gxy));
  const float e_min = 0.5f * ((gxx + gyy) - disc);
  return sycl::log(sycl::fmax(e_min, 0.f) + 1.f);
}

inline sycl::float2 vconv2(
    const sycl::local_accessor<sycl::float2, 2>& s, int r, int lane) {
  const sycl::float2 a = s[r + 3][lane];
  sycl::float2 acc(kW0 * a.x(), kW0 * a.y());

  sycl::float2 l = s[r + 2][lane], h = s[r + 4][lane];
  acc.x() = sycl::fma(kW1, l.x() + h.x(), acc.x());
  acc.y() = sycl::fma(kW1, l.y() + h.y(), acc.y());

  l = s[r + 1][lane];
  h = s[r + 5][lane];
  acc.x() = sycl::fma(kW2, l.x() + h.x(), acc.x());
  acc.y() = sycl::fma(kW2, l.y() + h.y(), acc.y());

  l = s[r][lane];
  h = s[r + 6][lane];
  acc.x() = sycl::fma(kW3, l.x() + h.x(), acc.x());
  acc.y() = sycl::fma(kW3, l.y() + h.y(), acc.y());
  return acc;
}

template <int BlockH, int RowsPerThread>
void launch_gftt(
    sycl::queue& q,
    const float* gradX,
    const float* gradY,
    float* values,
    int pitch_elems,
    int width,
    int height) {
  constexpr int kTileH = BlockH * RowsPerThread;
  constexpr int kSmemH = kTileH + 6;
  constexpr int kNumIters = (kSmemH + BlockH - 1) / BlockH;

  const size_t grid_x = static_cast<size_t>((width + 63) / 64);
  const size_t grid_y = static_cast<size_t>((height + kTileH - 1) / kTileH);

  sycl::range<2> lws(BlockH, 32);
  sycl::range<2> gws(grid_y * BlockH, grid_x * 32);

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> s_gx({BlockH, 70}, cgh);
    sycl::local_accessor<float, 2> s_gy({BlockH, 70}, cgh);

    sycl::local_accessor<sycl::float2, 2> s_xx({kSmemH, 32}, cgh);
    sycl::local_accessor<sycl::float2, 2> s_xy({kSmemH, 32}, cgh);
    sycl::local_accessor<sycl::float2, 2> s_yy({kSmemH, 32}, cgh);

    cgh.parallel_for(
        sycl::nd_range<2>(gws, lws),
        [=](sycl::nd_item<2> item) {
          const auto group = item.get_group();
          const int lane = static_cast<int>(item.get_local_id(1));
          const int wy = static_cast<int>(item.get_local_id(0));
          const int base_x = static_cast<int>(item.get_group(1)) * 64;
          const int x0 = base_x + lane * 2;
          const int y0 = static_cast<int>(item.get_group(0)) * kTileH;

          const bool interior_x = (base_x + 64 <= width);
          const int rx0 = reflect_idx(x0, width);
          const int rx1 = reflect_idx(x0 + 1, width);
          const int rx_halo = (lane < 3) ? reflect_idx(base_x - 3 + lane, width)
                                         : reflect_idx(base_x + 61 + lane, width);
          const int halo_slot = (lane < 3) ? lane : (64 + lane);

          for (int iter = 0; iter < kNumIters; ++iter) {
            const int r = wy + iter * BlockH;
            if (r < kSmemH) {
              const int ry = reflect_idx(y0 - 3 + r, height);
              const float* row_gx = gradX + static_cast<size_t>(ry) * pitch_elems;
              const float* row_gy = gradY + static_cast<size_t>(ry) * pitch_elems;

              if (interior_x) {
                const sycl::float2 vx = *reinterpret_cast<const sycl::float2*>(row_gx + x0);
                const sycl::float2 vy = *reinterpret_cast<const sycl::float2*>(row_gy + x0);
                s_gx[wy][lane * 2 + 3] = vx.x();
                s_gx[wy][lane * 2 + 4] = vx.y();
                s_gy[wy][lane * 2 + 3] = vy.x();
                s_gy[wy][lane * 2 + 4] = vy.y();
              } else {
                s_gx[wy][lane * 2 + 3] = row_gx[rx0];
                s_gx[wy][lane * 2 + 4] = row_gx[rx1];
                s_gy[wy][lane * 2 + 3] = row_gy[rx0];
                s_gy[wy][lane * 2 + 4] = row_gy[rx1];
              }
              if (lane < 6) {
                s_gx[wy][halo_slot] = row_gx[rx_halo];
                s_gy[wy][halo_slot] = row_gy[rx_halo];
              }
            }
            sycl::group_barrier(group);

            if (r < kSmemH) {
              const int c0 = lane * 2 + 3;
              float xx[8], xy[8], yy[8];
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                const float gx = s_gx[wy][c0 - 3 + t];
                const float gy = s_gy[wy][c0 - 3 + t];
                xx[t] = gx * gx;
                xy[t] = gx * gy;
                yy[t] = gy * gy;
              }

              s_xx[r][lane] = sycl::float2(
                  sycl::fma(kW3, xx[0] + xx[6], sycl::fma(kW2, xx[1] + xx[5], sycl::fma(kW1, xx[2] + xx[4], kW0 * xx[3]))),
                  sycl::fma(kW3, xx[1] + xx[7], sycl::fma(kW2, xx[2] + xx[6], sycl::fma(kW1, xx[3] + xx[5], kW0 * xx[4]))));
              s_xy[r][lane] = sycl::float2(
                  sycl::fma(kW3, xy[0] + xy[6], sycl::fma(kW2, xy[1] + xy[5], sycl::fma(kW1, xy[2] + xy[4], kW0 * xy[3]))),
                  sycl::fma(kW3, xy[1] + xy[7], sycl::fma(kW2, xy[2] + xy[6], sycl::fma(kW1, xy[3] + xy[5], kW0 * xy[4]))));
              s_yy[r][lane] = sycl::float2(
                  sycl::fma(kW3, yy[0] + yy[6], sycl::fma(kW2, yy[1] + yy[5], sycl::fma(kW1, yy[2] + yy[4], kW0 * yy[3]))),
                  sycl::fma(kW3, yy[1] + yy[7], sycl::fma(kW2, yy[2] + yy[6], sycl::fma(kW1, yy[3] + yy[5], kW0 * yy[4]))));
            }
            sycl::group_barrier(group);
          }

          if (x0 >= width) return;

#pragma unroll
          for (int i = 0; i < RowsPerThread; ++i) {
            const int r = wy + i * BlockH;
            const int out_y = y0 + r;
            if (out_y < height) {
              const sycl::float2 gxx = vconv2(s_xx, r, lane);
              const sycl::float2 gxy = vconv2(s_xy, r, lane);
              const sycl::float2 gyy = vconv2(s_yy, r, lane);

              const float m0 = gftt_measure(gxx.x(), gxy.x(), gyy.x());
              const float m1 = gftt_measure(gxx.y(), gxy.y(), gyy.y());

              float* dst = values + static_cast<size_t>(out_y) * pitch_elems + x0;
              if (x0 + 1 < width) {
                *reinterpret_cast<sycl::float2*>(dst) = sycl::float2(m0, m1);
              } else {
                *dst = m0;
              }
            }
          }
        });
  });
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: %s <image width> <image height> <repeat>\n", argv[0]);
    return 1;
  }

  const int width = atoi(argv[1]);
  const int height = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  if (width < 4 || height < 4 || repeat <= 0) {
    fprintf(stderr, "Invalid arguments: width >= 4, height >= 4, repeat > 0 required.\n");
    return 1;
  }

  const int pitch_elems = (width + 31) & ~31;
  const size_t pitched_elems = static_cast<size_t>(pitch_elems) * height;
  const size_t pitched_bytes = pitched_elems * sizeof(float);

  const size_t num_pixels = static_cast<size_t>(width) * height;
  std::vector<float> h_gradX(num_pixels);
  std::vector<float> h_gradY(num_pixels);
  std::vector<float> h_gradX_pitched(pitched_elems, 0.f);
  std::vector<float> h_gradY_pitched(pitched_elems, 0.f);
  std::vector<float> h_out_pitched(pitched_elems, 0.f);
  std::vector<float> h_ref(num_pixels);

  std::mt19937 gen(123);
  std::uniform_real_distribution<float> dist(-50.f, 50.f);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float gx = dist(gen);
      const float gy = dist(gen);
      const size_t packed_idx = static_cast<size_t>(y) * width + x;
      const size_t pitched_idx = static_cast<size_t>(y) * pitch_elems + x;
      h_gradX[packed_idx] = gx;
      h_gradY[packed_idx] = gy;
      h_gradX_pitched[pitched_idx] = gx;
      h_gradY_pitched[pitched_idx] = gy;
    }
  }

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  float* d_gradX = sycl::malloc_device<float>(pitched_elems, q);
  float* d_gradY = sycl::malloc_device<float>(pitched_elems, q);
  float* d_out = sycl::malloc_device<float>(pitched_elems, q);
  if (!d_gradX || !d_gradY || !d_out) {
    fprintf(stderr, "SYCL device memory allocation failed.\n");
    sycl::free(d_gradX, q);
    sycl::free(d_gradY, q);
    sycl::free(d_out, q);
    return 1;
  }

  q.memcpy(d_gradX, h_gradX_pitched.data(), pitched_bytes);
  q.memcpy(d_gradY, h_gradY_pitched.data(), pitched_bytes);
  q.wait();

  // Warmup
  launch_gftt<kBlockH, kRowsPerThread>(q, d_gradX, d_gradY, d_out, pitch_elems, width, height);
  q.wait();

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    launch_gftt<kBlockH, kRowsPerThread>(q, d_gradX, d_gradY, d_out, pitch_elems, width, height);
  }
  q.wait();
  auto end = std::chrono::steady_clock::now();

  const double avg_us =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1e-3 / repeat;
  printf("Image size: %d x %d, repeat: %d\n", width, height, repeat);
  printf("Average kernel execution time: %.3f (us)\n", avg_us);

  q.memcpy(h_out_pitched.data(), d_out, pitched_bytes).wait();

  gftt_reference(h_gradX.data(), h_gradY.data(), h_ref.data(), width, height);

  float max_abs_err = 0.f;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float err = gftt_abs_error(h_out_pitched[static_cast<size_t>(y) * pitch_elems + x],
                                       h_ref[static_cast<size_t>(y) * width + x]);
      if (err > max_abs_err) {
        max_abs_err = err;
      }
    }
  }
  printf("Max abs error: %e -> %s\n", max_abs_err, (max_abs_err < 1e-4f) ? "PASS" : "FAIL");

  sycl::free(d_gradX, q);
  sycl::free(d_gradY, q);
  sycl::free(d_out, q);

  return (max_abs_err < 1e-4f) ? 0 : 1;
}
