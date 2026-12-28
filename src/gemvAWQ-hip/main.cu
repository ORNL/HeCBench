/*
 * Modified from NVIDIA [TRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/tree/d37b507f41a87457fe9f10f7459d08f5db235745/cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv)
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
@article{lin2023awq,
  title={AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration},
  author={Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Dang, Xingyu and Han, Song},
  journal={arXiv},
  year={2023}
}
*/

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include "dequantize.cuh"
#include "reference.h"

// Exit with a message when a HIP API call fails
#define CHECK(call)                                                   \
  do {                                                                \
    hipError_t err_ = (call);                                         \
    if (err_ != hipSuccess) {                                         \
      fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,   \
              #call, hipGetErrorString(err_));                        \
      exit(1);                                                        \
    }                                                                 \
  } while (0)

#define PACK_FACTOR 8
#define MEM_ACCESS_SIZE 128

// Reduce sum within the warp using the tree reduction algorithm.
template <typename float_t, int Num, int WarpSize>
__device__ __forceinline__ static void warp_reduce(float_t* psum, float (*out_smem)[Num * 4])
{
  // kInterleave = 4
      float fpsum[Num];
      #pragma unroll
      for (int i = 0; i < Num; ++i)
      {
          fpsum[i] = static_cast<float>(psum[i]);
      }

      #pragma unroll
      for (int i = 0; i < Num; ++i)
      {
          // T0 + T1 + T8 + T9 + T16 + T17 + T24 + T25 (kInterleave = 4)
          if constexpr (WarpSize == 64)
              fpsum[i] += __shfl_xor(fpsum[i], 32);
          fpsum[i] += __shfl_xor(fpsum[i], 16);
          fpsum[i] += __shfl_xor(fpsum[i], 8);
          fpsum[i] += __shfl_xor(fpsum[i], 1);
      }
      __syncthreads();
      int warp = threadIdx.x / WarpSize, lane = threadIdx.x % WarpSize;
      if (lane == 0 || lane == 2 || lane == 4 || lane == 6)
      {
          #pragma unroll
          for (int i = 0; i < Num; ++i)
          {
              out_smem[warp][i * 4 + lane / 2] = fpsum[i];
          }
      }
      __syncthreads();
};

__device__ __forceinline__ int make_divisible(int c, int divisor){
  return (c + divisor - 1) / divisor;
}

__device__ __forceinline__
float2 half22float2(half2 val) {
    return __half22float2(val);
}

inline __device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

template<typename T, int num> struct packed_as;
template<> struct packed_as<float,  2>         { using type = float2; };
template<> struct packed_as<half,  2>          { using type = half2; };

__device__ __forceinline__
half2 half2half2(half x) {
    return __half2half2(x);
}

template <typename half_t, int NPerBlock, int Batch, int BlockSize, int GroupSize, int WarpSize>
__global__ void gemv_kernel(
  const half_t* __restrict__ inputs,
  const uint32_t*__restrict__ weight,
  const half_t* __restrict__ scales,
  const half_t* __restrict__ zeros,
        half_t* __restrict__ outputs, 
  const int IC, const int OC)
{
    using half2_t = typename packed_as<half_t, 2>::type;
    using accum_t = float;
    using accum2_t = typename packed_as<accum_t, 2>::type;

    const int kStride = 64;
    const int kElemsPerThread = MEM_ACCESS_SIZE / 4;
    const int kThreadsNumPerTile = kStride / kElemsPerThread;

    // static constexpr int kShuffleSize = 32;
    static constexpr int kShuffleBasicTile = 2;
    static constexpr int kShuffleContinous = 4;
    static constexpr int kShuffleStrided = 4;

    constexpr int Num = NPerBlock * Batch;
    constexpr int kInterleave = 4;

    alignas(16) half_t local_inputs[kElemsPerThread];
    alignas(16) uint32_t local_qweights[MEM_ACCESS_SIZE / 32];
    alignas(16) half_t half_weight_buffer[kElemsPerThread]; 
    alignas(16) half_t dequantized_weight[kElemsPerThread * NPerBlock];
    alignas(16) half_t local_scale[NPerBlock];
    alignas(16) half_t local_scaled_zeros[NPerBlock];

    accum_t psum[Num];
    for (int i = 0; i < Num; ++i)
        psum[i] = static_cast<accum_t>(0.f);
    
    __shared__ float out_smem[BlockSize / WarpSize * 2][Num * kInterleave];

    const int blk_row_offset = blockIdx.x * NPerBlock * kInterleave;
    const int thd_row_offset = (threadIdx.x / kThreadsNumPerTile) % kInterleave;
    const int act_k_offset = threadIdx.x / (kThreadsNumPerTile * kInterleave) * kStride
                               + (threadIdx.x % kThreadsNumPerTile) * kElemsPerThread;
    const int group_offset = act_k_offset / GroupSize;

    // TODO: use make_divisible
    const uint32_t* blk_weight_ptr = weight + (size_t)blk_row_offset * IC / PACK_FACTOR;
    const half_t* scale_ptr = scales + blk_row_offset + thd_row_offset + group_offset * OC;
    const half_t* zeros_ptr = zeros + blk_row_offset + thd_row_offset + group_offset * OC;
    const half_t* inputs_ptr = inputs + act_k_offset;

    const int act_forward_step = BlockSize * kElemsPerThread / kInterleave;
    const int scale_forward_step = act_forward_step / GroupSize * OC;

    // Main loop iteration, each block completes the outputs for several OCs
    for (int kk = threadIdx.x * kElemsPerThread; kk < IC * kInterleave; kk += BlockSize * kElemsPerThread)
    {
        // Load qweight, scales and scaled_zeros
        #pragma unroll
        for (int idx = 0; idx < NPerBlock; ++idx)
        {
            // use float4 to load weights, each thread load 32 int4 numbers (1 x float4, 128 bit)
            *((float4*)(local_qweights)) = 
                *((float4*)(blk_weight_ptr + (idx * kInterleave * IC + kk)/ PACK_FACTOR));
            local_scale[idx] = *(scale_ptr + idx * kInterleave);
            local_scaled_zeros[idx] = *(zeros_ptr + idx * kInterleave);
            
            // Map int4 qweight to fp format 
            #pragma unroll
            for (int i = 0; i < MEM_ACCESS_SIZE / 32; ++i)
            {
                // Converts 32 bits (8 x int4) to 8 fp16
                dequantize_s4_to_fp16x2(*reinterpret_cast<half2_t *>(local_qweights + i), reinterpret_cast<uint4 *>(half_weight_buffer + i * PACK_FACTOR));
            }

            // Dequantize (apply s/z) and shuffle elements to match the weight packing format
            #pragma unroll
            for (int i = 0; i < kShuffleContinous; ++i)
            {
                #pragma unroll
                for (int j = 0; j < kShuffleStrided; ++j)
                {
                    half2_t w = 
                        *reinterpret_cast<half2_t*>(
                          half_weight_buffer + (i + j * kShuffleContinous)* kShuffleBasicTile
                        );
                    w = __hfma2(w, half2half2(local_scale[idx]), half2half2(local_scaled_zeros[idx]));
                    dequantized_weight[((i * kShuffleStrided + j) * kShuffleBasicTile + 0) 
                          * NPerBlock + idx]
                        = w.x;
                    dequantized_weight[((i * kShuffleStrided + j) * kShuffleBasicTile + 1)
                            * NPerBlock + idx]
                        = w.y;
                }
            }            
        }  
        #pragma unroll
        for (int batch_idx = 0; batch_idx < Batch; ++batch_idx)
        {
            const half_t* local_inputs_ptr = inputs_ptr + batch_idx * IC;
            #pragma unroll
            for (int idx = 0; idx < kElemsPerThread / 8; ++idx)
            {
                // load activation, 8 halves (128 bits) / step.
                *((float4*)(local_inputs + idx * 8)) = *((float4*)(local_inputs_ptr + idx * 8));
            }
            // Perform the MACs
            #pragma unroll
            for (int x = 0; x < NPerBlock / 2; ++x)
            {
                #pragma unroll
                for (int y = 0; y < kElemsPerThread; ++y)
                {
                    accum2_t prod = half22float2(__hmul2(*reinterpret_cast<half2_t*>(dequantized_weight + y * NPerBlock + x * 2), half2half2(local_inputs[y])));
                    *reinterpret_cast<accum2_t*>(psum + batch_idx * NPerBlock + x * 2)
                        = prod + *reinterpret_cast<accum2_t*>(psum + batch_idx * NPerBlock + x * 2);
                }
            }
        }
        inputs_ptr += act_forward_step;
        scale_ptr += scale_forward_step;
        zeros_ptr += scale_forward_step;
    }

    warp_reduce<accum_t, Num, WarpSize>(psum, out_smem);

    // Num * Interleave = batch * NPerBlock * Interleave -> 1 thread_block write back num
    for (int i = threadIdx.x; i < Num * kInterleave; i += BlockSize)
    {
        int batch_idx = i / (NPerBlock * kInterleave);
        int oc_idx = i % (NPerBlock * kInterleave);
        float acc = 0.f;
        for (int j = 0; j < BlockSize / WarpSize; ++j)
        {
            acc += out_smem[j][i];
        }
        outputs[batch_idx * OC + blk_row_offset + oc_idx] = static_cast<half_t>(acc);
    }
}

int main(int argc, char* argv[])
{
    if (argc != 4) {
      printf("Usage: %s <number of input channels> <number of output channels> <repeat>\n", argv[0]);
      return 1;
    }
    const int k = atoi(argv[1]);
    const int n = atoi(argv[2]);
    const int repeat = atoi(argv[3]);

    // The kernel processes 64 input channels and 8 output channels at a time
    if (k <= 0 || k % 64 != 0 || k > INT_MAX / 8 || n <= 0 || n % 8 != 0 || repeat <= 0) {
      printf("The number of input channels must be a positive multiple of 64, "
             "the number of output channels a positive multiple of 8, "
             "and the repeat count positive\n");
      return 1;
    }

    // The warp size is 32 or 64 depending on the device
    int warp_size = 0;
    CHECK(hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, 0));
    if (warp_size != 32 && warp_size != 64) {
      printf("Unsupported warp size: %d\n", warp_size);
      return 1;
    }

    using half_t = half;

    constexpr int GROUP_SIZE = 64;
    constexpr int M = 1;  // [1,7]

    half_t *d_in_feats, *d_out_feats, *d_zeros, *d_scales;
    uint32_t *d_kernel;

    half_t *h_in_feats, *h_out_feats, *h_zeros, *h_scales;
    uint32_t *h_kernel;

    size_t in_feats_size = (size_t)M * k;
    size_t in_feats_size_bytes = in_feats_size * sizeof(half_t);

    size_t kernel_size = (size_t)k * n / 8;
    size_t kernel_size_bytes = kernel_size * sizeof(uint32_t);

    size_t scales_size = (size_t)k * n / GROUP_SIZE;
    size_t scales_size_bytes = scales_size * sizeof(half_t);

    size_t zeros_size = (size_t)k * n / GROUP_SIZE;
    size_t zeros_size_bytes = zeros_size * sizeof(half_t);

    size_t out_feats_size = (size_t)M * n;
    size_t out_feats_size_bytes = out_feats_size * sizeof(half_t);
     
    CHECK(hipMalloc(&d_in_feats, in_feats_size_bytes));
    CHECK(hipMalloc(&d_out_feats, out_feats_size_bytes));
    CHECK(hipMalloc(&d_zeros, zeros_size_bytes));
    CHECK(hipMalloc(&d_scales, scales_size_bytes));
    CHECK(hipMalloc(&d_kernel, kernel_size_bytes));

    h_in_feats = (half_t*) malloc (in_feats_size_bytes);
    h_out_feats = (half_t*) malloc (out_feats_size_bytes);
    h_kernel = (uint32_t*) malloc (kernel_size_bytes);
    h_zeros = (half_t*) malloc (zeros_size_bytes);
    h_scales = (half_t*) malloc (scales_size_bytes);

    init_data(h_in_feats, h_kernel, h_scales, h_zeros,
              in_feats_size, kernel_size, scales_size);

    CHECK(hipMemcpy(d_in_feats, h_in_feats, in_feats_size_bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_kernel, h_kernel, kernel_size_bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_scales, h_scales, scales_size_bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_zeros, h_zeros, zeros_size_bytes, hipMemcpyHostToDevice));
    
    static constexpr int N_PER_BLOCK = 2;
    static constexpr int K_INTERLEAVE = 4;
    static constexpr int BLOCK_SIZE = 256;

    dim3 num_blocks(n / N_PER_BLOCK / K_INTERLEAVE);
    dim3 num_threads(BLOCK_SIZE);

    auto run_kernel = [&] () {
      if (warp_size == 64)
        gemv_kernel<half_t, N_PER_BLOCK, M, BLOCK_SIZE, GROUP_SIZE, 64>
                 <<<num_blocks, num_threads>>>(
                  d_in_feats, d_kernel, d_scales, d_zeros, d_out_feats, k, n);
      else
        gemv_kernel<half_t, N_PER_BLOCK, M, BLOCK_SIZE, GROUP_SIZE, 32>
                 <<<num_blocks, num_threads>>>(
                  d_in_feats, d_kernel, d_scales, d_zeros, d_out_feats, k, n);
    };

    // Exclude the one-time cost of loading the kernel from the timing
    run_kernel();
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    CHECK(hipMemcpy(h_out_feats, d_out_feats, out_feats_size_bytes, hipMemcpyDeviceToHost));

    bool ok = verify(h_in_feats, h_kernel, h_scales, h_zeros, h_out_feats, k, n,
                     [](half_t x) { return __half2float(x); });
    printf("%s\n", ok ? "PASS" : "FAIL");

    if (ok) {
      auto start = std::chrono::steady_clock::now();

      for (int i = 0; i < repeat; i++) {
        run_kernel();
      }

      CHECK(hipGetLastError());
      CHECK(hipDeviceSynchronize());
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average execution time of gemv kernel: %f (us)\n", (time * 1e-3f) / repeat);
      printf("Estimated bandwidth: %lf (GB/s)\n",     \
           (4 / 8.0 * n * k + sizeof(half_t) * ((double)n + k)) / (time * 1.0 / repeat));
    }

    CHECK(hipFree(d_in_feats));
    CHECK(hipFree(d_out_feats));
    CHECK(hipFree(d_zeros));
    CHECK(hipFree(d_scales));
    CHECK(hipFree(d_kernel));
    free(h_in_feats);
    free(h_out_feats);
    free(h_zeros);
    free(h_scales);
    free(h_kernel);
    return ok ? 0 : 1;
}
