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
#include <algorithm>
#include <chrono>
#include <exception>
#include "dequantize.h"
#include "reference.h"
#include "sycl_enqueue.h"

#define PACK_FACTOR 8
#define MEM_ACCESS_SIZE 128

// Reduce sum within the warp using the tree reduction algorithm.
template <typename float_t, int Num, int warp_size>
inline static void warp_reduce(float_t *psum,
                                        float (*out_smem)[Num * 4],
                                        const sycl::nd_item<3> &item)
{
  // kInterleave = 4
      float fpsum[Num];
      #pragma unroll
      for (int i = 0; i < Num; ++i)
      {
          fpsum[i] = static_cast<float>(psum[i]);
      }

      auto sg = item.get_sub_group();

      #pragma unroll
      for (int i = 0; i < Num; ++i)
      {
          // T0 + T1 + T8 + T9 + T16 + T17 + T24 + T25 (kInterleave = 4)
          if constexpr (warp_size == 64)
              fpsum[i] += sycl::permute_group_by_xor(sg, fpsum[i], 32);
          fpsum[i] += sycl::permute_group_by_xor(sg, fpsum[i], 16);
          fpsum[i] += sycl::permute_group_by_xor(sg, fpsum[i], 8);
          fpsum[i] += sycl::permute_group_by_xor(sg, fpsum[i], 1);
      }
      item.barrier(sycl::access::fence_space::local_space);

      // Derive the ids from the local id. On AMD GPUs, get_group_linear_id() reads
      // the work-group size from the dispatch packet, which is in host memory
      int warp = item.get_local_id(2) / warp_size,
          lane = item.get_local_id(2) % warp_size;
      if (lane == 0 || lane == 2 || lane == 4 || lane == 6)
      {
          #pragma unroll
          for (int i = 0; i < Num; ++i)
          {
              out_smem[warp][i * 4 + lane / 2] = fpsum[i];
          }
      }
      item.barrier(sycl::access::fence_space::local_space);
};

inline int make_divisible(int c, int divisor) {
  return (c + divisor - 1) / divisor;
}

inline sycl::float2 half22float2(sycl::half2 val) {
    return val.convert<float, sycl::rounding_mode::automatic>();
}


template<typename T, int num> struct packed_as;
template <> struct packed_as<float, 2> { using type = sycl::float2; };
template <> struct packed_as<sycl::half, 2> { using type = sycl::half2; };

inline sycl::half2 half2half2(sycl::half x) {
  return sycl::half2(x);
}

template <typename half_t, int NPerBlock, int Batch, int BlockSize,
          int GroupSize, int WARP_SIZE>
void gemv_kernel(const half_t *__restrict__ inputs,
                 const uint32_t *__restrict__ weight,
                 const half_t *__restrict__ scales,
                 const half_t *__restrict__ zeros, half_t *__restrict__ outputs,
                 const int IC, const int OC, const sycl::nd_item<3> &item,
                 float out_smem[BlockSize / WARP_SIZE * 2][NPerBlock * Batch * 4])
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

    const int blk_row_offset = item.get_group(2) * NPerBlock * kInterleave;
    const int thd_row_offset =
        (item.get_local_id(2) / kThreadsNumPerTile) % kInterleave;
    const int act_k_offset =
        item.get_local_id(2) / (kThreadsNumPerTile * kInterleave) *
            kStride +
        (item.get_local_id(2) % kThreadsNumPerTile) * kElemsPerThread;
    const int group_offset = act_k_offset / GroupSize;

    // TODO: use make_divisible
    const uint32_t* blk_weight_ptr = weight + (size_t)blk_row_offset * IC / PACK_FACTOR;
    const half_t* scale_ptr = scales + blk_row_offset + thd_row_offset + group_offset * OC;
    const half_t* zeros_ptr = zeros + blk_row_offset + thd_row_offset + group_offset * OC;
    const half_t* inputs_ptr = inputs + act_k_offset;

    const int act_forward_step = BlockSize * kElemsPerThread / kInterleave;
    const int scale_forward_step = act_forward_step / GroupSize * OC;

    // Main loop iteration, each block completes the outputs for several OCs
    for (int kk = item.get_local_id(2) * kElemsPerThread;
         kk < IC * kInterleave; kk += BlockSize * kElemsPerThread)
    {
        // Load qweight, scales and scaled_zeros
        #pragma unroll
        for (int idx = 0; idx < NPerBlock; ++idx)
        {
            // use float4 to load weights, each thread load 32 int4 numbers (1 x float4, 128 bit)
            *((sycl::float4 *)(local_qweights)) = *(
                (sycl::float4 *)(blk_weight_ptr +
                                 (idx * kInterleave * IC + kk) / PACK_FACTOR));
            local_scale[idx] = *(scale_ptr + idx * kInterleave);
            local_scaled_zeros[idx] = *(zeros_ptr + idx * kInterleave);
            
            // Map int4 qweight to fp format 
            #pragma unroll
            for (int i = 0; i < MEM_ACCESS_SIZE / 32; ++i)
            {
                // Converts 32 bits (8 x int4) to 8 fp16
                dequantize_s4_to_fp16x2(
                    *reinterpret_cast<half2_t *>(local_qweights + i),
                    reinterpret_cast<sycl::uint4 *>(half_weight_buffer +
                                                    i * PACK_FACTOR));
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
                    w = sycl::fma(w, half2half2(local_scale[idx]),
                                  half2half2(local_scaled_zeros[idx]));
                    dequantized_weight
                        [((i * kShuffleStrided + j) * kShuffleBasicTile + 0) *
                             NPerBlock +
                         idx] = w.x();
                    dequantized_weight
                        [((i * kShuffleStrided + j) * kShuffleBasicTile + 1) *
                             NPerBlock +
                         idx] = w.y();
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
                *((sycl::float4 *)(local_inputs + idx * 8)) =
                    *((sycl::float4 *)(local_inputs_ptr + idx * 8));
            }
            // Perform the MACs
            #pragma unroll
            for (int x = 0; x < NPerBlock / 2; ++x)
            {
                #pragma unroll
                for (int y = 0; y < kElemsPerThread; ++y)
                {
                    accum2_t prod = half22float2(
                        *reinterpret_cast<half2_t *>(dequantized_weight +
                                                     y * NPerBlock + x * 2) *
                        half2half2(local_inputs[y]));
                    *reinterpret_cast<accum2_t*>(psum + batch_idx * NPerBlock + x * 2)
                        = prod + *reinterpret_cast<accum2_t*>(psum + batch_idx * NPerBlock + x * 2);
                }
            }
        }
        inputs_ptr += act_forward_step;
        scale_ptr += scale_forward_step;
        zeros_ptr += scale_forward_step;
    }

    warp_reduce<accum_t, Num, WARP_SIZE>(psum, out_smem, item);

    // Num * Interleave = batch * NPerBlock * Interleave -> 1 thread_block write back num
    for (int i = item.get_local_id(2); i < Num * kInterleave;
         i += BlockSize)
    {
        int batch_idx = i / (NPerBlock * kInterleave);
        int oc_idx = i % (NPerBlock * kInterleave);
        float acc = 0.f;
        for (int j = 0; j < BlockSize / WARP_SIZE; ++j)
        {
            acc += out_smem[j][i];
        }
        outputs[batch_idx * OC + blk_row_offset + oc_idx] = static_cast<half_t>(acc);
    }
}

int main(int argc, char* argv[])
try {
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

    using half_t = sycl::half;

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

    // Rethrow asynchronous errors, which are reported by wait_and_throw()
    auto async_handler = [] (sycl::exception_list errors) {
      for (const std::exception_ptr &e : errors) std::rethrow_exception(e);
    };

#ifdef USE_GPU
    sycl::queue q(sycl::gpu_selector_v, async_handler, sycl::property::queue::in_order());
#else
    sycl::queue q(sycl::cpu_selector_v, async_handler, sycl::property::queue::in_order());
#endif

    if (!q.get_device().has(sycl::aspect::fp16)) {
      fprintf(stderr, "The device does not support half-precision floating-point\n");
      return 1;
    }

    d_in_feats = (half_t *)sycl::malloc_device(in_feats_size_bytes, q);
    d_out_feats = (half_t *)sycl::malloc_device(out_feats_size_bytes, q);
    d_zeros = (half_t *)sycl::malloc_device(zeros_size_bytes, q);
    d_scales = (half_t *)sycl::malloc_device(scales_size_bytes, q);
    d_kernel = (uint32_t *)sycl::malloc_device(kernel_size_bytes, q);

    // malloc_device returns a null pointer when an allocation fails
    if (!d_in_feats || !d_out_feats || !d_zeros || !d_scales || !d_kernel) {
      fprintf(stderr, "Device memory allocation failed\n");
      return 1;
    }

    h_in_feats = (half_t*) malloc (in_feats_size_bytes);
    h_out_feats = (half_t*) malloc (out_feats_size_bytes);
    h_kernel = (uint32_t*) malloc (kernel_size_bytes);
    h_zeros = (half_t*) malloc (zeros_size_bytes);
    h_scales = (half_t*) malloc (scales_size_bytes);

    init_data(h_in_feats, h_kernel, h_scales, h_zeros,
              in_feats_size, kernel_size, scales_size);

    q.memcpy(d_in_feats, h_in_feats, in_feats_size_bytes);
    q.memcpy(d_kernel, h_kernel, kernel_size_bytes);
    q.memcpy(d_scales, h_scales, scales_size_bytes);
    q.memcpy(d_zeros, h_zeros, zeros_size_bytes);
    q.wait_and_throw();

    static constexpr int N_PER_BLOCK = 2;
    static constexpr int K_INTERLEAVE = 4;
    static constexpr int BLOCK_SIZE = 256;

    sycl::range<3> gws (1, 1, n / N_PER_BLOCK / K_INTERLEAVE * BLOCK_SIZE);
    sycl::range<3> lws (1, 1, BLOCK_SIZE);

    // The kernel requires a sub-group size of 32 or 64
    auto sg_sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
    auto sg_supported = [&] (size_t size) {
      return std::find(sg_sizes.begin(), sg_sizes.end(), size) != sg_sizes.end();
    };
    const int sg_size = sg_supported(32) ? 32 : (sg_supported(64) ? 64 : 0);
    if (sg_size == 0) {
      printf("The device does not support a sub-group size of 32 or 64\n");
      return 1;
    }

    auto run_kernel = [&] () {
      if (sg_size == 64)
        submit(q, [&](sycl::handler &cgh) {
           sycl::local_accessor<
               float[BLOCK_SIZE / 64 * 2][N_PER_BLOCK * M * K_INTERLEAVE], 0>
               out_smem_acc(cgh);
           nd_launch(cgh,
             sycl::nd_range<3>(gws, lws), [=](sycl::nd_item<3> item)
             [[sycl::reqd_sub_group_size(64)]] {
               gemv_kernel<half_t, N_PER_BLOCK, M, BLOCK_SIZE, GROUP_SIZE, 64>(
                 d_in_feats, d_kernel, d_scales, d_zeros, d_out_feats, k, n,
                 item, out_smem_acc);
             });
        });
      else
        submit(q, [&](sycl::handler &cgh) {
           sycl::local_accessor<
               float[BLOCK_SIZE / 32 * 2][N_PER_BLOCK * M * K_INTERLEAVE], 0>
               out_smem_acc(cgh);
           nd_launch(cgh,
             sycl::nd_range<3>(gws, lws), [=](sycl::nd_item<3> item)
             [[sycl::reqd_sub_group_size(32)]] {
               gemv_kernel<half_t, N_PER_BLOCK, M, BLOCK_SIZE, GROUP_SIZE, 32>(
                 d_in_feats, d_kernel, d_scales, d_zeros, d_out_feats, k, n,
                 item, out_smem_acc);
             });
        });
    };

    // Exclude the one-time cost of building the kernel from the timing
    run_kernel();
    q.wait_and_throw();

    q.memcpy(h_out_feats, d_out_feats, out_feats_size_bytes);
    q.wait_and_throw();

    bool ok = verify(h_in_feats, h_kernel, h_scales, h_zeros, h_out_feats, k, n,
                     [](half_t x) { return float(x); });
    printf("%s\n", ok ? "PASS" : "FAIL");

    if (ok) {
      auto start = std::chrono::steady_clock::now();

      for (int i = 0; i < repeat; i++) {
        run_kernel();
      }

      q.wait_and_throw();
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average execution time of gemv kernel: %f (us)\n", (time * 1e-3f) / repeat);
      printf("Estimated bandwidth: %lf (GB/s)\n",     \
           (4 / 8.0 * n * k + sizeof(half_t) * ((double)n + k)) / (time * 1.0 / repeat));
    }

    sycl::free(d_in_feats, q);
    sycl::free(d_out_feats, q);
    sycl::free(d_zeros, q);
    sycl::free(d_scales, q);
    sycl::free(d_kernel, q);
    free(h_in_feats);
    free(h_out_feats);
    free(h_zeros);
    free(h_scales);
    free(h_kernel);
    return ok ? 0 : 1;
}
catch (const std::exception &e) {
    // sycl::exception is derived from std::exception
    fprintf(stderr, "Exception caught: %s\n", e.what());
    return 1;
}
