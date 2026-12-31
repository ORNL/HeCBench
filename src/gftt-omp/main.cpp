#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <omp.h>
#include "reference.h"

namespace {

#pragma omp declare target
constexpr float kW0 = 0.383103f;  // tap  0
constexpr float kW1 = 0.241843f;  // taps +-1
constexpr float kW2 = 0.060626f;  // taps +-2
constexpr float kW3 = 0.005980f;  // taps +-3

constexpr int kBlockH = 8;        // 256 threads/team
constexpr int kRowsPerThread = 3; // 64 x 24 output tile per team

inline int reflect_idx(int i, int n) {
  if (i < 0) i = -i - 1;
  if (i >= n) i = 2 * n - i - 1;
  return (i < 0) ? 0 : ((i >= n) ? (n - 1) : i);
}

inline float gftt_measure(float gxx, float gxy, float gyy) {
  const float diff = gxx - gyy;
  const float disc = sqrtf(fmaf(diff, diff, 4.f * gxy * gxy));
  const float e_min = 0.5f * ((gxx + gyy) - disc);
  return logf(fmaxf(e_min, 0.f) + 1.f);
}

struct alignas(8) Float2 {
  float x;
  float y;
};

inline Float2 vconv2(const Float2 s[][32], int r, int lane) {
  const Float2 a = s[r + 3][lane];
  Float2 acc{kW0 * a.x, kW0 * a.y};

  Float2 l = s[r + 2][lane], h = s[r + 4][lane];
  acc.x = fmaf(kW1, l.x + h.x, acc.x);
  acc.y = fmaf(kW1, l.y + h.y, acc.y);

  l = s[r + 1][lane];
  h = s[r + 5][lane];
  acc.x = fmaf(kW2, l.x + h.x, acc.x);
  acc.y = fmaf(kW2, l.y + h.y, acc.y);

  l = s[r][lane];
  h = s[r + 6][lane];
  acc.x = fmaf(kW3, l.x + h.x, acc.x);
  acc.y = fmaf(kW3, l.y + h.y, acc.y);
  return acc;
}
#pragma omp end declare target

template <int BlockH, int RowsPerThread>
void launch_gftt(
    const float* __restrict__ gradX,
    const float* __restrict__ gradY,
    float* __restrict__ values,
    int pitch_elems,
    int width,
    int height) {
  constexpr int kTileH = BlockH * RowsPerThread;
  constexpr int kSmemH = kTileH + 6;
  constexpr int kNumIters = (kSmemH + BlockH - 1) / BlockH;
  constexpr int kThreads = 32 * BlockH;

  const int grid_x = (width + 63) / 64;
  const int grid_y = (height + kTileH - 1) / kTileH;
  const int num_teams = grid_x * grid_y;

  #pragma omp target teams num_teams(num_teams) thread_limit(kThreads)
  {
    float s_gx[BlockH][70];
    float s_gy[BlockH][70];

    Float2 s_xx[kSmemH][32];
    Float2 s_xy[kSmemH][32];
    Float2 s_yy[kSmemH][32];

    #pragma omp parallel num_threads(kThreads)
    {
      const int tid = omp_get_thread_num();
      const int lane = tid & 31;
      const int wy = tid >> 5;
      const int bid = omp_get_team_num();
      const int bx = bid % grid_x;
      const int by = bid / grid_x;
      const int base_x = bx * 64;
      const int x0 = base_x + lane * 2;
      const int y0 = by * kTileH;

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
            s_gx[wy][lane * 2 + 3] = row_gx[x0];
            s_gx[wy][lane * 2 + 4] = row_gx[x0 + 1];
            s_gy[wy][lane * 2 + 3] = row_gy[x0];
            s_gy[wy][lane * 2 + 4] = row_gy[x0 + 1];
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
        #pragma omp barrier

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

          s_xx[r][lane] = Float2{
              fmaf(kW3, xx[0] + xx[6], fmaf(kW2, xx[1] + xx[5], fmaf(kW1, xx[2] + xx[4], kW0 * xx[3]))),
              fmaf(kW3, xx[1] + xx[7], fmaf(kW2, xx[2] + xx[6], fmaf(kW1, xx[3] + xx[5], kW0 * xx[4])))};
          s_xy[r][lane] = Float2{
              fmaf(kW3, xy[0] + xy[6], fmaf(kW2, xy[1] + xy[5], fmaf(kW1, xy[2] + xy[4], kW0 * xy[3]))),
              fmaf(kW3, xy[1] + xy[7], fmaf(kW2, xy[2] + xy[6], fmaf(kW1, xy[3] + xy[5], kW0 * xy[4])))};
          s_yy[r][lane] = Float2{
              fmaf(kW3, yy[0] + yy[6], fmaf(kW2, yy[1] + yy[5], fmaf(kW1, yy[2] + yy[4], kW0 * yy[3]))),
              fmaf(kW3, yy[1] + yy[7], fmaf(kW2, yy[2] + yy[6], fmaf(kW1, yy[3] + yy[5], kW0 * yy[4])))};
        }
        #pragma omp barrier
      }

      if (x0 < width) {
        #pragma unroll
        for (int i = 0; i < RowsPerThread; ++i) {
          const int r = wy + i * BlockH;
          const int out_y = y0 + r;
          if (out_y < height) {
            const Float2 gxx = vconv2(s_xx, r, lane);
            const Float2 gxy = vconv2(s_xy, r, lane);
            const Float2 gyy = vconv2(s_yy, r, lane);

            const float m0 = gftt_measure(gxx.x, gxy.x, gyy.x);
            const float m1 = gftt_measure(gxx.y, gxy.y, gyy.y);

            float* dst = values + static_cast<size_t>(out_y) * pitch_elems + x0;
            dst[0] = m0;
            if (x0 + 1 < width) {
              dst[1] = m1;
            }
          }
        }
      }
    }
  }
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

  const float* gradX = h_gradX_pitched.data();
  const float* gradY = h_gradY_pitched.data();
  float* out = h_out_pitched.data();

  double avg_us = 0.0;
  #pragma omp target data map(to: gradX[0:pitched_elems], gradY[0:pitched_elems]) \
                          map(from: out[0:pitched_elems])
  {
    // Warmup
    launch_gftt<kBlockH, kRowsPerThread>(gradX, gradY, out, pitch_elems, width, height);

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) {
      launch_gftt<kBlockH, kRowsPerThread>(gradX, gradY, out, pitch_elems, width, height);
    }
    auto end = std::chrono::steady_clock::now();

    avg_us =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1e-3 / repeat;
  }

  printf("Image size: %d x %d, repeat: %d\n", width, height, repeat);
  printf("Average kernel execution time: %.3f (us)\n", avg_us);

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

  return (max_abs_err < 1e-4f) ? 0 : 1;
}
