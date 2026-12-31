// Walsh-Hadamard rotation followed by MXFP4 quantization
//
// Each row of `dim` activations (bf16 or fp16) is
//   1. rotated by the normalized Walsh-Hadamard matrix, y = H x / sqrt(dim),
//   2. cut into groups of 32 elements, and every group gets one E8M0 scale
//      2^(e-127), the smallest power of two that is >= absmax / 6, and
//   3. converted to E2M1 (FP4) with round-to-nearest-even and packed two
//      values per byte (even element in the low nibble).
//
//
// The cross-lane exchange is selectable and each choice is timed:
//   shfl     __shfl_xor_sync (SHFL.BFLY)
//   shfl_idx __shfl_sync from lane ^ d (SHFL.IDX)
//   smem     all values of a step staged through shared memory

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <chrono>
#include <random>
#include <vector>
#include <new>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "reference.h"

#define GPU_CHECK(call)                                                        \
  do {                                                                         \
    const cudaError_t error_ = (call);                                         \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA error at %s:%d: %s failed: %s\n",                  \
              __FILE__, __LINE__, #call, cudaGetErrorString(error_));          \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  } while (0)

static constexpr int WARMUP = 100;

enum Exchange { EX_SHFL, EX_SHFL_IDX, EX_SMEM };
static const Exchange kVariants[] = {EX_SHFL, EX_SHFL_IDX, EX_SMEM};
static const char* exchange_name(Exchange e) {
  switch (e) {
    case EX_SHFL:     return "shfl";
    case EX_SHFL_IDX: return "shfl_idx";
    case EX_SMEM:     return "smem";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// fp16 input format (bf16 and the rest of the arithmetic are in reference.h)
// ---------------------------------------------------------------------------
struct FP16 {
  static __host__ __device__ __forceinline__ float to_f(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
  }
  static __host__ __device__ __forceinline__ uint16_t from_f(float f) {
    const __half_raw r = __float2half_rn(f);
    return r.x;
  }
  static const char* name() { return "fp16"; }
};

// ---------------------------------------------------------------------------
// Cross-lane exchange
// ---------------------------------------------------------------------------

// Orders the shared-memory accesses of a wave
__device__ __forceinline__ void wave_sync() {
  __syncwarp();
}

// The value held by lane ^ D
template <int D, int WAVE, Exchange EX>
__device__ __forceinline__ float lane_xor(float v, const int lane) {
  static_assert(D >= 1 && D < WAVE && (D & (D - 1)) == 0, "bad lane distance");
  static_assert(EX != EX_SMEM, "smem exchanges whole steps");
  if constexpr (EX == EX_SHFL) {
    return __shfl_xor_sync(0xffffffffu, v, D, WAVE);
  } else {
    return __shfl_sync(0xffffffffu, v, lane ^ D, WAVE);
  }
}

// One butterfly stage between lanes D apart. ws is the wave's slice of the
// shared buffer (smem variant only).
template <int D, int VEC, int WAVE, Exchange EX>
__device__ __forceinline__ void cross_lane_step(float (&af)[VEC], const int lane, float* ws) {
  const bool low = (lane & D) == 0;
  if constexpr (EX == EX_SMEM) {
#pragma unroll
    for (int j = 0; j < VEC; j++) ws[j * WAVE + lane] = af[j];
    wave_sync();
#pragma unroll
    for (int j = 0; j < VEC; j++) {
      const float x = ws[j * WAVE + (lane ^ D)];
      af[j] = low ? af[j] + x : x - af[j];
    }
    wave_sync();
  } else {
#pragma unroll
    for (int j = 0; j < VEC; j++) {
      const float x = lane_xor<D, WAVE, EX>(af[j], lane);
      af[j] = low ? af[j] + x : x - af[j];
    }
  }
}

// max of the values held by a lane pair (2k, 2k+1)
template <int WAVE, Exchange EX>
__device__ __forceinline__ float pair_max(float v, const int lane, float* ws) {
  if constexpr (EX == EX_SMEM) {
    ws[lane] = v;
    wave_sync();
    const float x = ws[lane ^ 1];
    wave_sync();
    return fmaxf(v, x);
  } else {
    return fmaxf(v, lane_xor<1, WAVE, EX>(v, lane));
  }
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------
template <class Fmt, int DIM, int WAVE, Exchange EX>
__global__ __launch_bounds__(WAVE)
void hadamard_fp4_kernel(uint8_t* __restrict__ out,
                         uint8_t* __restrict__ scales,
                         const uint16_t* __restrict__ in,
                         const int64_t rows)
{
  constexpr int VEC = elems_per_lane<DIM>();       // elements per lane
  constexpr int TPR = DIM / VEC;                   // lanes per row
  constexpr int ROWS_PER_WAVE = WAVE / TPR;
  constexpr int TPG = MX_GROUP / VEC;              // lanes per scale group (2 or 1)
  static_assert(WAVE % TPR == 0, "a row must not straddle waves");

  __shared__ float smem[EX == EX_SMEM ? VEC * WAVE : 1];

  // one wave per block
  const int lane = threadIdx.x;
  float* ws = smem;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_WAVE + lane / TPR;
  const int col = (lane % TPR) * VEC;
  const bool valid = row < rows;

  // load VEC contiguous elements
  uint4 raw[VEC * 2 / 16];
  if (valid) {
    const uint4* src = reinterpret_cast<const uint4*>(in + row * DIM + col);
#pragma unroll
    for (int i = 0; i < VEC * 2 / 16; i++) raw[i] = src[i];
  } else {
#pragma unroll
    for (int i = 0; i < VEC * 2 / 16; i++) raw[i] = make_uint4(0, 0, 0, 0);
  }
  uint16_t h[VEC];
  memcpy(h, raw, sizeof(h));

  float af[VEC];
#pragma unroll
  for (int i = 0; i < VEC; i++) af[i] = Fmt::to_f(h[i]);

  // transform bits inside the lane (distances 1 .. VEC/2)
#pragma unroll
  for (int hh = 1; hh < VEC; hh <<= 1) {
#pragma unroll
    for (int j = 0; j < VEC / 2; j++) {
      const int i0 = (j / hh) * (2 * hh) + (j % hh);
      const int i1 = i0 + hh;
      const float x0 = af[i0];
      const float x1 = af[i1];
      af[i0] = x0 + x1;
      af[i1] = x0 - x1;
    }
  }

  // transform bits across lanes: partners are lane ^ 1, 2, 4, ... TPR/2
  if constexpr (TPR > 1)  cross_lane_step<1,  VEC, WAVE, EX>(af, lane, ws);
  if constexpr (TPR > 2)  cross_lane_step<2,  VEC, WAVE, EX>(af, lane, ws);
  if constexpr (TPR > 4)  cross_lane_step<4,  VEC, WAVE, EX>(af, lane, ws);
  if constexpr (TPR > 8)  cross_lane_step<8,  VEC, WAVE, EX>(af, lane, ws);
  if constexpr (TPR > 16) cross_lane_step<16, VEC, WAVE, EX>(af, lane, ws);

  constexpr float dim_rsqrt = rotate_dim_rsqrt<DIM>();
#pragma unroll
  for (int i = 0; i < VEC; i++) af[i] *= dim_rsqrt;

  // largest magnitude of the 32-element group this lane belongs to
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < VEC; i++) amax = fmaxf(amax, fabsf(af[i]));
  if constexpr (TPG == 2) amax = pair_max<WAVE, EX>(amax, lane, ws);

  const uint8_t e = group_scale_e8m0(amax);
  const float inv = e8m0_inverse(e);

  if (valid && (lane % TPG) == 0)
    scales[row * (DIM / MX_GROUP) + col / MX_GROUP] = e;

  // quantize and pack two values per byte
  uint32_t words[VEC / 8];
#pragma unroll
  for (int w = 0; w < VEC / 8; w++) {
    uint32_t packed = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int i = w * 8 + k * 2;
      const uint32_t b = e2m1_encode(af[i] * inv) |
                         (static_cast<uint32_t>(e2m1_encode(af[i + 1] * inv)) << 4);
      packed |= b << (8 * k);
    }
    words[w] = packed;
  }
  if (valid) {
    uint8_t* dst = out + (row * DIM + col) / 2;
    if constexpr (VEC == 16) {
      *reinterpret_cast<uint2*>(dst) = make_uint2(words[0], words[1]);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(words[0], words[1], words[2], words[3]);
    }
  }
}

// ---------------------------------------------------------------------------
// Launch helpers: dimension, wave size and exchange are template parameters
// ---------------------------------------------------------------------------
template <class Fmt, int DIM, int WAVE, Exchange EX>
static void launch_one(uint8_t* out, uint8_t* scales, const uint16_t* in, int64_t rows) {
  constexpr int rows_per_block = WAVE / (DIM / elems_per_lane<DIM>());
  const unsigned grid = static_cast<unsigned>((rows + rows_per_block - 1) / rows_per_block);
  hadamard_fp4_kernel<Fmt, DIM, WAVE, EX><<<grid, WAVE>>>(out, scales, in, rows);
}

template <class Fmt, int WAVE, Exchange EX>
static bool launch_dim(int dim, uint8_t* out, uint8_t* scales, const uint16_t* in, int64_t rows) {
  switch (dim) {
    case 128:  launch_one<Fmt, 128,  WAVE, EX>(out, scales, in, rows); return true;
    case 256:  launch_one<Fmt, 256,  WAVE, EX>(out, scales, in, rows); return true;
    case 512:  launch_one<Fmt, 512,  WAVE, EX>(out, scales, in, rows); return true;
    case 1024: launch_one<Fmt, 1024, WAVE, EX>(out, scales, in, rows); return true;
  }
  return false;
}

template <class Fmt, int WAVE>
static bool launch_ex(Exchange ex, int dim, uint8_t* out, uint8_t* scales,
                      const uint16_t* in, int64_t rows) {
  switch (ex) {
    case EX_SHFL:     return launch_dim<Fmt, WAVE, EX_SHFL>(dim, out, scales, in, rows);
    case EX_SHFL_IDX: return launch_dim<Fmt, WAVE, EX_SHFL_IDX>(dim, out, scales, in, rows);
    case EX_SMEM:     return launch_dim<Fmt, WAVE, EX_SMEM>(dim, out, scales, in, rows);
  }
  return false;
}

template <class Fmt>
static bool launch(int wave, Exchange ex, int dim, uint8_t* out, uint8_t* scales,
                   const uint16_t* in, int64_t rows) {
  return launch_ex<Fmt, 32>(ex, dim, out, scales, in, rows);
}

// ---------------------------------------------------------------------------
template <class Fmt>
static int run(int64_t rows, int dim, int repeat) {
  cudaDeviceProp prop;
  int device;
  GPU_CHECK(cudaGetDevice(&device));
  GPU_CHECK(cudaGetDeviceProperties(&prop, device));
  const int wave = prop.warpSize;
  if (wave != 32) {
    fprintf(stderr, "Error: unsupported wave size %d\n", wave);
    return EXIT_FAILURE;
  }
  printf("Device: %s (sm_%d%d), wave size %d\n", prop.name,
         prop.major, prop.minor, wave);
  printf("Shape of input tensor: ( %" PRId64 " %d )  dtype=%s  group=%d\n",
         rows, dim, Fmt::name(), MX_GROUP);
  printf("Warmup iterations: %d\n", WARMUP);

  const int64_t n = rows * dim;
  const int64_t nscale = n / MX_GROUP;
  const int64_t nbytes_out = n / 2;

  uint16_t* d_in;
  uint8_t *d_out, *d_scale;
  GPU_CHECK(cudaMalloc(&d_in, n * sizeof(uint16_t)));
  GPU_CHECK(cudaMalloc(&d_out, nbytes_out));
  GPU_CHECK(cudaMalloc(&d_scale, nscale));

  const int num_variants = sizeof(kVariants) / sizeof(kVariants[0]);
  bool all_ok = true;

  // Make, upload and check the input chunk by chunk. Every variant runs on the
  // rows of the chunk and its output is compared with the host reference.
  std::vector<int64_t> bad_scale(num_variants, 0), bad_data(num_variants, 0),
                       bad_bound(num_variants, 0);
  {
    const int64_t chunk_elems = std::min<int64_t>(rows, CHUNK_ROWS) * dim;
    std::vector<uint16_t> h_in(chunk_elems);
    std::vector<float> h_x(chunk_elems), ref_rot(chunk_elems);
    std::vector<uint8_t> ref_out(chunk_elems / 2), ref_scale(chunk_elems / MX_GROUP);
    std::vector<uint8_t> h_out(chunk_elems / 2), h_scale(chunk_elems / MX_GROUP);

    for (int64_t r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
      const int64_t cr = std::min<int64_t>(CHUNK_ROWS, rows - r0);
      make_input_chunk<Fmt>(r0 / CHUNK_ROWS, cr, dim, h_in.data(), h_x.data());
      reference_rows(dim, cr, h_x.data(), ref_rot.data(), ref_scale.data(), ref_out.data());
      GPU_CHECK(cudaMemcpy(d_in + r0 * dim, h_in.data(), cr * dim * sizeof(uint16_t), cudaMemcpyHostToDevice));

      for (int v = 0; v < num_variants; v++) {
        const Exchange ex = kVariants[v];
        GPU_CHECK(cudaMemset(d_out + r0 * dim / 2, 0xa5, cr * dim / 2));
        GPU_CHECK(cudaMemset(d_scale + r0 * dim / MX_GROUP, 0xa5, cr * dim / MX_GROUP));
        if (!launch<Fmt>(wave, ex, dim, d_out + r0 * dim / 2, d_scale + r0 * dim / MX_GROUP, d_in + r0 * dim, cr)) {
          fprintf(stderr, "Error: unsupported configuration\n");
          return EXIT_FAILURE;
        }
        GPU_CHECK(cudaGetLastError());
        GPU_CHECK(cudaMemcpy(h_out.data(), d_out + r0 * dim / 2, cr * dim / 2, cudaMemcpyDeviceToHost));
        GPU_CHECK(cudaMemcpy(h_scale.data(), d_scale + r0 * dim / MX_GROUP, cr * dim / MX_GROUP, cudaMemcpyDeviceToHost));
        check_rows(dim, cr, h_out.data(), h_scale.data(), ref_out.data(), ref_scale.data(),
                   ref_rot.data(), bad_scale[v], bad_data[v], bad_bound[v]);
      }
    }
  }

  for (int v = 0; v < num_variants; v++) {
    const bool ok = bad_scale[v] == 0 && bad_data[v] == 0 && bad_bound[v] == 0;
    all_ok = all_ok && ok;
    printf("[%s] %s\n", exchange_name(kVariants[v]), ok ? "PASS" : "FAIL");
    if (!ok)
      fprintf(stderr, "  mismatching scales: %" PRId64 " of %" PRId64 ", mismatching bytes: %" PRId64
                      " of %" PRId64 ", values outside the error bound: %" PRId64 "\n",
              bad_scale[v], nscale, bad_data[v], nbytes_out, bad_bound[v]);
  }

  // timing of the whole tensor
  const double bytes = static_cast<double>(n) * 2 + nbytes_out + nscale;
  std::vector<double> avg_us(num_variants);
  for (int v = 0; v < num_variants; v++) {
    const Exchange ex = kVariants[v];

    // warmup, not included in the timing
    for (int i = 0; i < WARMUP; i++)
      launch<Fmt>(wave, ex, dim, d_out, d_scale, d_in, rows);
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaDeviceSynchronize());

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++)
      launch<Fmt>(wave, ex, dim, d_out, d_scale, d_in, rows);
    GPU_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    avg_us[v] = ns * 1e-3 / repeat;
    printf("Average kernel execution time (%s): %f (us)\n", exchange_name(ex), avg_us[v]);
    printf("Effective bandwidth (%s): %f (GB/s)\n", exchange_name(ex), bytes / (avg_us[v] * 1e3));
  }

  printf("Speedup over %s:", exchange_name(kVariants[0]));
  for (int v = 1; v < num_variants; v++)
    printf(" %s %.3fx", exchange_name(kVariants[v]), avg_us[0] / avg_us[v]);
  printf("\n");

  GPU_CHECK(cudaFree(d_in));
  GPU_CHECK(cudaFree(d_out));
  GPU_CHECK(cudaFree(d_scale));
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char* argv[]) {
  if (argc < 4 || argc > 5) {
    printf("Usage: %s <number of rows> <dimension: 128|256|512|1024> <repeat> [bf16|fp16]\n",
           argv[0]);
    return 1;
  }
  const long rows_l = atol(argv[1]);
  const int dim = atoi(argv[2]);
  const int repeat = atoi(argv[3]);
  const char* dtype = argc > 4 ? argv[4] : "bf16";

  // the grid has at most one block per row (dim 1024), and a grid has at most 2^31 - 1 blocks
  if (rows_l <= 0 || rows_l > 2147483647L) {
    fprintf(stderr, "Error: rows must be in [1, 2147483647]\n");
    return 1;
  }
  if (dim != 128 && dim != 256 && dim != 512 && dim != 1024) {
    fprintf(stderr, "Error: dimension must be 128, 256, 512 or 1024 (got %d)\n", dim);
    return 1;
  }
  if (repeat <= 0) {
    fprintf(stderr, "Error: repeat count must be positive (got %d)\n", repeat);
    return 1;
  }
  const bool is_bf16 = strcmp(dtype, "bf16") == 0;
  if (!is_bf16 && strcmp(dtype, "fp16") != 0) {
    fprintf(stderr, "Error: unknown dtype '%s' (valid: bf16 fp16)\n", dtype);
    return 1;
  }
  const int64_t rows = rows_l;

  if (!self_test()) {
    printf("FAIL\n");
    return 1;
  }
  try {
    return is_bf16 ? run<BF16>(rows, dim, repeat) : run<FP16>(rows, dim, repeat);
  } catch (const std::bad_alloc&) {
    fprintf(stderr, "Error: out of host memory\n");
    return 1;
  }
}
