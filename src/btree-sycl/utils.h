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

#pragma once

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace memoryUtil {
template <typename DataT>
void cpyToHost(sycl::queue &q, DataT *&src_data, DataT *dst_data, std::size_t count) {
  q.memcpy(dst_data, src_data, sizeof(DataT) * count).wait();
}

template <typename DataT>
void cpyToDevice(sycl::queue &q, DataT *src_data, DataT *&dst_data, std::size_t count) {
  q.memcpy(dst_data, src_data, sizeof(DataT) * count).wait();
}

template <typename DataT>
void deviceAlloc(sycl::queue &q, DataT *&src_data, std::size_t count) {
  src_data = sycl::malloc_device<DataT>(count, q);
  if (src_data == nullptr) {
    std::cerr << "Failed to allocate " << sizeof(DataT) * count
              << " bytes of device memory" << std::endl;
    exit(1);
  }
}

template <typename DataT, typename ByteT>
void deviceSet(sycl::queue &q, DataT *&src_data, std::size_t count, ByteT value) {
  q.memset(src_data, value, sizeof(DataT) * count).wait();
}

template <typename DataT>
void deviceFree(sycl::queue &q, DataT *src_data) {
  sycl::free(src_data, q);
}
}  // namespace memoryUtil

#define LANEID_REVERSED(laneId) (31 - laneId)

inline unsigned lane_id(sycl::nd_item<1> &item) {
  return item.get_local_id(0) & 0x1F;
}

// Warp primitives over a 32-wide sub-group. Out-of-range shifts return the
// caller's own value, as __shfl_up_sync/__shfl_down_sync do in CUDA.
inline uint32_t ballot32(sycl::sub_group sg, bool pred) {
  uint32_t mask = 0;
  sycl::ext::oneapi::group_ballot(sg, pred).extract_bits(mask);
  return mask;
}

template <typename T>
inline T shfl_up(sycl::sub_group sg, T x, uint32_t delta) {
  T y = sycl::shift_group_right(sg, x, delta);
  return (sg.get_local_linear_id() >= delta) ? y : x;
}

template <typename T>
inline T shfl_down(sycl::sub_group sg, T x, uint32_t delta) {
  T y = sycl::shift_group_left(sg, x, delta);
  return (sg.get_local_linear_id() + delta < 32) ? y : x;
}

// Each tree node is processed by one 32-wide sub-group (a "tree warp").
// Devices that offer 32-wide sub-groups run the kernels with that size.
// Devices whose sub-groups are all wider (wave64) run 32-item work-groups
// instead, so a wavefront never holds two tree warps: two warps sharing a
// wavefront run in lockstep and deadlock on the node locks.
inline bool has_sub_group_32(sycl::queue &q) {
  auto sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  bool has32 = false;
  size_t min_size = ~size_t(0);
  for (size_t s : sizes) {
    has32 = has32 || (s == WARP_WIDTH);
    min_size = std::min(min_size, s);
  }
  if (!has32 && min_size < WARP_WIDTH) {
    std::cerr << "The device does not support sub-groups of "
              << WARP_WIDTH << " or more work-items" << std::endl;
    exit(1);
  }
  return has32;
}

#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#define REQD_SUB_GROUP_SIZE_32
#else
#define REQD_SUB_GROUP_SIZE_32 [[sycl::reqd_sub_group_size(WARP_WIDTH)]]
#endif

template <typename KernelT>
void launch_warps(sycl::queue &q, bool sg32, std::size_t num_threads,
                  std::size_t block_size, KernelT kernel) {
  if (!sg32) block_size = WARP_WIDTH;
  const std::size_t num_blocks = (num_threads + block_size - 1) / block_size;
  const sycl::nd_range<1> range(num_blocks * block_size, block_size);
  q.submit([&](sycl::handler &cgh) {
    if (sg32)
      cgh.parallel_for(range, [=](sycl::nd_item<1> item) REQD_SUB_GROUP_SIZE_32 {
        kernel(item);
      });
    else
      cgh.parallel_for(range, [=](sycl::nd_item<1> item) {
        kernel(item);
      });
  }).wait();
}
