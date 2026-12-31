#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include "reference.h"

#define HIP_CHECK(call)                                                         \
  do {                                                                          \
    const hipError_t err = (call);                                              \
    if (err != hipSuccess) {                                                    \
      fprintf(stderr, "HIP error %s:%d '%s': %s\n", __FILE__, __LINE__,         \
              #call, hipGetErrorString(err));                                   \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

namespace {

constexpr float kW0 = 0.383103f;  // tap  0
constexpr float kW1 = 0.241843f;  // taps +-1
constexpr float kW2 = 0.060626f;  // taps +-2
constexpr float kW3 = 0.005980f;  // taps +-3

constexpr int kBlockH = 8;        // 256 threads/block
constexpr int kRowsPerThread = 3; // 64 x 24 output tile per block

__device__ __forceinline__ void warp_sync() {
#if defined(__HIP_PLATFORM_NVIDIA__) || (defined(HIP_VERSION_MAJOR) && (HIP_VERSION_MAJOR >= 7))
  __syncwarp();
#else
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#endif
}

__device__ __forceinline__ int reflect_idx(int i, int n) {
  if (i < 0) i = -i - 1;
  if (i >= n) i = 2 * n - i - 1;
  return max(0, min(i, n - 1));
}

__device__ __forceinline__ float gftt_measure(float gxx, float gxy, float gyy) {
  const float diff = gxx - gyy;
  const float disc = __fsqrt_rn(fmaf(diff, diff, 4.f * gxy * gxy));
  const float e_min = 0.5f * ((gxx + gyy) - disc);
  return __logf(fmaxf(e_min, 0.f) + 1.f);
}

__device__ __forceinline__ float2 vconv2(const float2 s[][32], int r, int lane) {
  const float2 a = s[r + 3][lane];
  float2 acc = make_float2(kW0 * a.x, kW0 * a.y);

  float2 l = s[r + 2][lane], h = s[r + 4][lane];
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

}  // namespace

// Vectorized 64-wide GFTT kernel:
// - Each thread processes 2 adjacent columns (float2 coalesced loads/stores)
// - Per-warp 1D shared scratch for horizontal 7-tap symmetric Gaussian (no block barrier)
// - Single __syncthreads() before bank-conflict-free float2 vertical 7-tap symmetric Gaussian
template <int BlockH, int RowsPerThread>
__launch_bounds__(32 * BlockH)
__global__ void gftt_kernel(
    const float* __restrict__ gradX,
    const float* __restrict__ gradY,
    float* __restrict__ values,
    int pitch_elems,
    int width,
    int height) {
  constexpr int kTileH = BlockH * RowsPerThread;
  constexpr int kSmemH = kTileH + 6;
  static_assert((kSmemH % BlockH) % 2 == 0,
                "kSmemH % BlockH must be even to avoid intra-wave64 divergence");

  __shared__ float s_gx[BlockH][70];
  __shared__ float s_gy[BlockH][70];

  __shared__ float2 s_xx[kSmemH][32];
  __shared__ float2 s_xy[kSmemH][32];
  __shared__ float2 s_yy[kSmemH][32];

  const int lane = threadIdx.x;
  const int wy = threadIdx.y;
  const int base_x = blockIdx.x * 64;
  const int x0 = base_x + lane * 2;
  const int y0 = blockIdx.y * kTileH;

  const bool interior_x = (base_x + 64 <= width);
  const int rx0 = reflect_idx(x0, width);
  const int rx1 = reflect_idx(x0 + 1, width);
  const int rx_halo = (lane < 3) ? reflect_idx(base_x - 3 + lane, width)
                                 : reflect_idx(base_x + 61 + lane, width);
  const int halo_slot = (lane < 3) ? lane : (64 + lane);

  for (int r = wy; r < kSmemH; r += BlockH) {
    const int ry = reflect_idx(y0 - 3 + r, height);
    const float* row_gx = gradX + static_cast<size_t>(ry) * pitch_elems;
    const float* row_gy = gradY + static_cast<size_t>(ry) * pitch_elems;

    if (interior_x) {
      const float2 vx = __ldg(reinterpret_cast<const float2*>(row_gx + x0));
      const float2 vy = __ldg(reinterpret_cast<const float2*>(row_gy + x0));
      s_gx[wy][lane * 2 + 3] = vx.x;
      s_gx[wy][lane * 2 + 4] = vx.y;
      s_gy[wy][lane * 2 + 3] = vy.x;
      s_gy[wy][lane * 2 + 4] = vy.y;
    } else {
      s_gx[wy][lane * 2 + 3] = __ldg(row_gx + rx0);
      s_gx[wy][lane * 2 + 4] = __ldg(row_gx + rx1);
      s_gy[wy][lane * 2 + 3] = __ldg(row_gy + rx0);
      s_gy[wy][lane * 2 + 4] = __ldg(row_gy + rx1);
    }
    if (lane < 6) {
      s_gx[wy][halo_slot] = __ldg(row_gx + rx_halo);
      s_gy[wy][halo_slot] = __ldg(row_gy + rx_halo);
    }
    warp_sync();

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

    s_xx[r][lane] = make_float2(
        fmaf(kW3, xx[0] + xx[6], fmaf(kW2, xx[1] + xx[5], fmaf(kW1, xx[2] + xx[4], kW0 * xx[3]))),
        fmaf(kW3, xx[1] + xx[7], fmaf(kW2, xx[2] + xx[6], fmaf(kW1, xx[3] + xx[5], kW0 * xx[4]))));
    s_xy[r][lane] = make_float2(
        fmaf(kW3, xy[0] + xy[6], fmaf(kW2, xy[1] + xy[5], fmaf(kW1, xy[2] + xy[4], kW0 * xy[3]))),
        fmaf(kW3, xy[1] + xy[7], fmaf(kW2, xy[2] + xy[6], fmaf(kW1, xy[3] + xy[5], kW0 * xy[4]))));
    s_yy[r][lane] = make_float2(
        fmaf(kW3, yy[0] + yy[6], fmaf(kW2, yy[1] + yy[5], fmaf(kW1, yy[2] + yy[4], kW0 * yy[3]))),
        fmaf(kW3, yy[1] + yy[7], fmaf(kW2, yy[2] + yy[6], fmaf(kW1, yy[3] + yy[5], kW0 * yy[4]))));
    // Order this row's s_gx/s_gy reads before the next iteration's writes (WAR).
    if (r + BlockH < kSmemH) warp_sync();
  }
  __syncthreads();

  if (x0 >= width) return;

#pragma unroll
  for (int i = 0; i < RowsPerThread; ++i) {
    const int r = wy + i * BlockH;
    const int out_y = y0 + r;
    if (out_y < height) {
      const float2 gxx = vconv2(s_xx, r, lane);
      const float2 gxy = vconv2(s_xy, r, lane);
      const float2 gyy = vconv2(s_yy, r, lane);

      const float m0 = gftt_measure(gxx.x, gxy.x, gyy.x);
      const float m1 = gftt_measure(gxx.y, gxy.y, gyy.y);

      float* dst = values + static_cast<size_t>(out_y) * pitch_elems + x0;
      if (x0 + 1 < width) {
        *reinterpret_cast<float2*>(dst) = make_float2(m0, m1);
      } else {
        *dst = m0;
      }
    }
  }
}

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

  float *d_gradX = nullptr, *d_gradY = nullptr, *d_out = nullptr;
  HIP_CHECK(hipMalloc(&d_gradX, pitched_bytes));
  HIP_CHECK(hipMalloc(&d_gradY, pitched_bytes));
  HIP_CHECK(hipMalloc(&d_out, pitched_bytes));

  HIP_CHECK(hipMemcpy(d_gradX, h_gradX_pitched.data(), pitched_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gradY, h_gradY_pitched.data(), pitched_bytes, hipMemcpyHostToDevice));

  dim3 block(32, kBlockH);
  dim3 grid((width + 63) / 64,
            (height + kBlockH * kRowsPerThread - 1) / (kBlockH * kRowsPerThread));

  // Warmup
  gftt_kernel<kBlockH, kRowsPerThread><<<grid, block>>>(
      d_gradX, d_gradY, d_out, pitch_elems, width, height);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    gftt_kernel<kBlockH, kRowsPerThread><<<grid, block>>>(
        d_gradX, d_gradY, d_out, pitch_elems, width, height);
  }
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  auto end = std::chrono::steady_clock::now();

  const double avg_us =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1e-3 / repeat;
  printf("Image size: %d x %d, repeat: %d\n", width, height, repeat);
  printf("Average kernel execution time: %.3f (us)\n", avg_us);

  HIP_CHECK(hipMemcpy(h_out_pitched.data(), d_out, pitched_bytes, hipMemcpyDeviceToHost));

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

  HIP_CHECK(hipFree(d_gradX));
  HIP_CHECK(hipFree(d_gradY));
  HIP_CHECK(hipFree(d_out));

  return (max_abs_err < 1e-4f) ? 0 : 1;
}
