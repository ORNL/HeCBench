/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <sycl/sycl.hpp>
#include "verify.cpp"

using uint4 = sycl::uint4;

// Scan four consecutive keys per work-item in local-ID order. The
// work-group collective is independent of the device's sub-group size.
static uint4 scan4(sycl::nd_item<1> item, const uint4 values)
{
  const uint xy = values.x() + values.y();
  const uint xyz = xy + values.z();
  const uint prefix = sycl::exclusive_scan_over_group(
      item.get_group(), xyz + values.w(), sycl::plus<uint>());
  return uint4(prefix, prefix + values.x(), prefix + xy, prefix + xyz);
}

uint4 rank4(sycl::nd_item<1> &item, const uint4 preds, uint &numtrue)
{
  int localId = item.get_local_id(0);
  int localSize = item.get_local_range(0);

  uint4 address = scan4(item, preds);

  if (localId == localSize - 1)
  {
    numtrue = address.w() + preds.w();
  }
  item.barrier(sycl::access::fence_space::local_space);

  uint4 rank;
  int idx = localId*4;
  rank.x() = (preds.x()) ? address.x() : numtrue + idx - address.x();
  rank.y() = (preds.y()) ? address.y() : numtrue + idx + 1 - address.y();
  rank.z() = (preds.z()) ? address.z() : numtrue + idx + 2 - address.z();
  rank.w() = (preds.w()) ? address.w() : numtrue + idx + 3 - address.w();

  return rank;
}

void radixSortBlocksKeysK(
    sycl::nd_item<1> &item,
    uint*__restrict keysIn,
    uint*__restrict keysOut,
    const uint nbits,
    const uint startbit,
    uint*__restrict sMem,
    uint &numtrue)
{
  int globalId = item.get_global_id(0);
  int localId = item.get_local_id(0);
  int localSize = item.get_local_range(0);

  uint4 key = reinterpret_cast<uint4*>(keysIn)[globalId];

  item.barrier(sycl::access::fence_space::local_space);

  for(uint shift = startbit; shift < (startbit + nbits); ++shift)
  {
    uint4 lsb;
    lsb.x() = !((key.x() >> shift) & 0x1);
    lsb.y() = !((key.y() >> shift) & 0x1);
    lsb.z() = !((key.z() >> shift) & 0x1);
    lsb.w() = !((key.w() >> shift) & 0x1);

    uint4 r;

    r = rank4(item, lsb, numtrue);

    // This arithmetic strides the ranks across 4 CTA_SIZE regions
    sMem[(r.x() & 3) * localSize + (r.x() >> 2)] = key.x();
    sMem[(r.y() & 3) * localSize + (r.y() >> 2)] = key.y();
    sMem[(r.z() & 3) * localSize + (r.z() >> 2)] = key.z();
    sMem[(r.w() & 3) * localSize + (r.w() >> 2)] = key.w();
    item.barrier(sycl::access::fence_space::local_space);

    // The above allows us to read without 4-way bank conflicts:
    key.x() = sMem[localId];
    key.y() = sMem[localId +     localSize];
    key.z() = sMem[localId + 2 * localSize];
    key.w() = sMem[localId + 3 * localSize];

    item.barrier(sycl::access::fence_space::local_space);
  }

  reinterpret_cast<uint4*>(keysOut)[globalId] = key;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    printf("Usage: %s <number of keys> <repeat>\n", argv[0]);
    return 1;
  }
  const int N = atoi(argv[1]);  // assume a multiple of 512
  const int repeat = atoi(argv[2]);

  srand(512);
  uint *keys = (uint*) malloc (N * sizeof(uint));
  uint *out = (uint*) malloc (N * sizeof(uint));
  for (int i = 0; i < N; i++)  keys[i] = rand() % 16;

  const uint startbit = 0;
  const uint nbits = 4;
  const unsigned threads = 128;
  const unsigned teams = N/4/threads;

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  uint *d_keys = sycl::malloc_device<uint>(N, q);
  q.memcpy(d_keys, keys, sizeof(uint) * N);

  uint *d_tempKeys = sycl::malloc_device<uint>(N, q);

  sycl::range<1> gws (teams * threads);
  sycl::range<1> lws (threads);

  q.wait();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    q.submit([&] (sycl::handler &cgh) {
      sycl::local_accessor<uint, 1> sMem(sycl::range<1>(4*threads), cgh);
      sycl::local_accessor<uint, 0> numtrue(cgh);
      cgh.parallel_for<class radixSort_blocksKeys>(
        sycl::nd_range<1>(gws, lws), [=] (sycl::nd_item<1> item) {
        radixSortBlocksKeysK(item, d_keys, d_tempKeys,
                             nbits, startbit,
                             sMem.get_multi_ptr<sycl::access::decorated::no>().get(),
                             numtrue);
      });
    });

  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  q.memcpy(out, d_tempKeys, sizeof(uint) * N).wait();
  sycl::free(d_tempKeys, q);
  sycl::free(d_keys, q);

  bool check = verify(out, keys, threads, N);
  if (check)
    printf("PASS\n");
  else
    printf("FAIL\n");

  free(keys);
  free(out);
  return 0;
}
