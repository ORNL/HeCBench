/*Copyright(c) 2020, The Regents of the University of California, Davis.            */
/*                                                                                  */
/*                                                                                  */
/*Redistribution and use in source and binary forms, with or without modification,  */
/*are permitted provided that the following conditions are met :                    */
/*                                                                                  */
/*1. Redistributions of source code must retain the above copyright notice, this    */
/*list of conditions and the following disclaimer.                                  */
/*2. Redistributions in binary form must reproduce the above copyright notice,      */
/*this list of conditions and the following disclaimer in the documentation         */
/*and / or other materials provided with the distribution.                          */
/*                                                                                  */
/*THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND   */
/*ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED     */
/*WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.*/
/*IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,  */
/*INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES(INCLUDING, BUT */
/*NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR*/
/*PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, */
/*WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT(INCLUDING NEGLIGENCE OR OTHERWISE) */
/*ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE        */
/*POSSIBILITY OF SUCH DAMAGE.                                                       */
/************************************************************************************/
/************************************************************************************/

#pragma once

#include <hip/hip_runtime.h>
#include <iostream>

//#define DEBUG
namespace memoryUtil {
template<typename DataT>
hipError_t cpyToHost(DataT*& src_data, DataT* dst_data, std::size_t count) {
  return hipMemcpy(dst_data, src_data, sizeof(DataT) * count, hipMemcpyDeviceToHost);
}

template<typename DataT>
hipError_t cpyToDevice(DataT* src_data, DataT*& dst_data, std::size_t count) {
  return hipMemcpy(dst_data, src_data, sizeof(DataT) * count, hipMemcpyHostToDevice);
}

template<typename DataT>
hipError_t deviceAlloc(DataT*& src_data, std::size_t count) {
  return hipMalloc((void**)&src_data, sizeof(DataT) * count);
}

template<typename DataT, typename ByteT>
hipError_t deviceSet(DataT*& src_data, std::size_t count, ByteT value) {
  return hipMemset(src_data, value, sizeof(DataT) * count);
}

template<typename DataT>
hipError_t deviceFree(DataT* src_data) {
  return hipFree(src_data);
}
}  // namespace memoryUtil

#define CHECK_ERROR(call)                                                               \
  do {                                                                                  \
    hipError_t err = call;                                                             \
    if (err != hipSuccess) {                                                           \
      printf("HIP error at %s %d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
    }                                                                                   \
  } while (0)

#define LANEID_REVERSED(laneId) (31 - laneId)

__device__ __forceinline__ unsigned lane_id() {
  return threadIdx.x & 0x1F;
}

// The tree works on 32-lane warps (one tree node per warp), and every kernel
// launches blocks of exactly WARP_WIDTH threads. On a 32-lane wavefront a block
// is one wave; on a 64-lane wavefront it is one wave with lanes 32..63 inactive.
static_assert(WARP_WIDTH == 32, "the B-tree node layout assumes 32 lanes");

// CUDA __ballot_sync returns one bit per lane of a 32-thread warp, whereas
// HIP's __ballot returns a 64-bit mask on both wave sizes. Take the 32 bits
// of the half this lane belongs to. (__lane_id() & 32) is 0 on wave32.
__device__ __forceinline__ unsigned ballot32(int pred) {
  return static_cast<unsigned>(__ballot(pred) >> (__lane_id() & 32));
}
