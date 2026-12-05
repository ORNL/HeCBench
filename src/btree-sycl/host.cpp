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

#include <cstdint>

namespace GpuBTree {
template <typename KeyT, typename ValueT, typename SizeT, typename AllocatorT>
int GpuBTreeMap<KeyT, ValueT, SizeT, AllocatorT>::initBTree(
    uint32_t *&d_root, uint32_t *d_pool, uint32_t *d_count, sycl::queue &stream_id) {
  uint32_t *root = d_root;
  launch_warps(stream_id, _sg32, WARP_WIDTH, WARP_WIDTH,
               [=](sycl::nd_item<1> &item) {
    kernels::init_btree(root, d_pool, d_count, item);
  });

  return 0;
}

template <typename KeyT, typename ValueT, typename SizeT, typename AllocatorT>
int GpuBTreeMap<KeyT, ValueT, SizeT, AllocatorT>::insertKeys(
    uint32_t *&d_root, KeyT *&d_keys, ValueT *&d_values, SizeT &count,
    uint32_t *d_pool, uint32_t *d_count, sycl::queue &stream_id) {
  uint32_t *root = d_root;
  KeyT *keys = d_keys;
  ValueT *values = d_values;
  SizeT num_keys = count;
  launch_warps(stream_id, _sg32, num_keys, BLOCKSIZE_BUILD_,
               [=](sycl::nd_item<1> &item) {
    kernels::insert_keys(root, keys, values, num_keys, d_pool, d_count, item);
  });

  return 0;
}

template <typename KeyT, typename ValueT, typename SizeT, typename AllocatorT>
int GpuBTreeMap<KeyT, ValueT, SizeT, AllocatorT>::searchKeys(
    uint32_t *&d_root, KeyT *&d_queries, ValueT *&d_results, SizeT &count, uint32_t *d_pool,
    sycl::queue &stream_id) {
  uint32_t *root = d_root;
  KeyT *queries = d_queries;
  ValueT *results = d_results;
  SizeT num_queries = count;
  launch_warps(stream_id, _sg32, num_queries, BLOCKSIZE_SEARCH_,
               [=](sycl::nd_item<1> &item) {
    kernels::search_b_tree(root, queries, results, num_queries, d_pool, item);
  });

  return 0;
}

template <typename KeyT, typename ValueT, typename SizeT, typename AllocatorT>
int GpuBTreeMap<KeyT, ValueT, SizeT, AllocatorT>::deleteKeys(
    uint32_t *&d_root, KeyT *&d_queries, SizeT &count, uint32_t *d_pool, sycl::queue &stream_id) {
  uint32_t *root = d_root;
  KeyT *queries = d_queries;
  SizeT num_queries = count;
  launch_warps(stream_id, _sg32, num_queries, BLOCKSIZE_SEARCH_,
               [=](sycl::nd_item<1> &item) {
    kernels::delete_b_tree(root, queries, num_queries, d_pool, item);
  });

  return 0;
}

template <typename KeyT, typename ValueT, typename SizeT, typename AllocatorT>
int GpuBTreeMap<KeyT, ValueT, SizeT, AllocatorT>::rangeQuery(
    uint32_t *&d_root, KeyT *&d_queries_lower, KeyT *&d_queries_upper,
    ValueT *&d_range_results, SizeT &count, SizeT &range_lenght,
    uint32_t *d_pool,
    sycl::queue &stream_id) {
  const uint32_t block_size = 256;
  uint32_t *root = d_root;
  KeyT *lower = d_queries_lower;
  KeyT *upper = d_queries_upper;
  ValueT *results = d_range_results;
  SizeT num_queries = count;
  SizeT range_length = range_lenght;
  launch_warps(stream_id, _sg32, num_queries, block_size,
               [=](sycl::nd_item<1> &item) {
    kernels::range_b_tree(root, lower, upper, results, num_queries,
                          range_length, d_pool, item);
  });

  return 0;
}
};  // namespace GpuBTree
