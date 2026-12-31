/*
 * Gradient boosted decision tree kernels: quantile binning, split scoring,
 * sample partitioning, leaf fitting and ensemble prediction.
 *
 * Adapted from the CUDA kernels in https://github.com/NVlabs/gbrl
 * Copyright (c) 2024-2026, NVIDIA Corporation. All rights reserved.
 * See LICENSE for the MIT license terms.
 *
 * Observations are column-major (sample + n_samples * feature) for training
 * and row-major (sample * n_features + feature) for prediction, as in GBRL.
 *
 * Every kernel is launched with n_blocks work-groups of n_threads work-items.
 */
#ifndef GBDT_KERNELS_H
#define GBDT_KERNELS_H

#include <sycl/sycl.hpp>

#define THREADS_PER_BLOCK 256
#define MAX_THREADS_PER_BLOCK 1024

// Gain of a split that leaves too few samples in a child. It is finite because
// some compilers assume by default that infinities do not occur.
#define INVALID_GAIN -1e30f

inline sycl::nd_range<1> grid(const int n_blocks, const int n_threads)
{
  return sycl::nd_range<1>((size_t)n_blocks * n_threads, n_threads);
}

template <typename T>
inline T atomicAdd(T* var, const T val)
{
  auto atm = sycl::atomic_ref<T,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>(*var);
  return atm.fetch_add(val);
}

//---------------------------------------------------------------------------
// Quantile binning
//---------------------------------------------------------------------------

inline void transpose_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                             const float* __restrict__ in,
                             float* __restrict__ out,
                             const int n_rows, const int n_cols)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const size_t size = (size_t)n_rows * n_cols;
    const size_t i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (i < size) {
      const size_t row = i / n_cols, col = i % n_cols;
      out[col * n_rows + row] = in[i];
    }
  });
}

// Sort the sample indices of one feature per block.
// Every comparator of this bitonic network is ascending (the first step of each
// merge pairs mirrored elements), so elements beyond n_samples act as +infinity
// and any n_samples is sorted correctly, not only powers of two.
inline void bitonic_sort_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                                const float* __restrict__ obs,
                                int* __restrict__ indices,
                                const int n_samples)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int blockIdx = item.get_group(0);
    const int threadIdx = item.get_local_id(0);
    const int blockDim = item.get_local_range(0);
    const float* key = obs + (size_t)blockIdx * n_samples;
    int* index = indices + (size_t)blockIdx * n_samples;

    for (int i = threadIdx; i < n_samples; i += blockDim) index[i] = i;
    sycl::group_barrier(item.get_group());

    for (int k = 2; k / 2 < n_samples; k *= 2) {
      for (int j = k / 2; j > 0; j /= 2) {
        const int flip = (j == k / 2) ? k - 1 : j;
        for (int i = threadIdx; i < n_samples; i += blockDim) {
          const int p = i ^ flip;
          if (p > i && p < n_samples) {
            const int a = index[i], b = index[p];
            if (key[a] > key[b]) {
              index[i] = b;
              index[p] = a;
            }
          }
        }
        sycl::group_barrier(item.get_group());
      }
    }
  });
}

// One block per feature and one thread per bin. Distinct thresholds are written
// to the front of the feature's row of a separate array.
inline void quantile_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                            const float* __restrict__ obs,
                            const int* __restrict__ indices,
                            const int n_samples, const int n_bins,
                            float* __restrict__ values,
                            int* __restrict__ counts)
{
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> s_value(sycl::range<1>(n_threads), cgh);
    cgh.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
      const int blockIdx = item.get_group(0);
      const int bin = item.get_local_id(0);
      const size_t offset = (size_t)blockIdx * n_samples;

      const int base = n_samples / (n_bins + 1);
      const int rem = n_samples % (n_bins + 1);
      const int rank = base * (bin + 1) + (bin + 1 < rem ? bin + 1 : rem) - 1;
      s_value[bin] = obs[offset + indices[offset + rank]];
      sycl::group_barrier(item.get_group());

      int pos = 0;
      for (int i = 1; i <= bin; i++) pos += (s_value[i] != s_value[i-1]);
      if (bin == 0 || s_value[bin] != s_value[bin-1])
        values[blockIdx * n_bins + pos] = s_value[bin];
      if (bin == n_bins - 1) counts[blockIdx] = pos + 1;
    });
  });
}

inline void pack_candidates_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                                   const float* __restrict__ values,
                                   const int* __restrict__ offsets,
                                   const int n_bins,
                                   int* __restrict__ cand_feature,
                                   float* __restrict__ cand_value)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int f = item.get_group(0);
    const int threadIdx = item.get_local_id(0);
    const int pos = offsets[f] + threadIdx;
    if (pos < offsets[f+1]) {
      cand_feature[pos] = f;
      cand_value[pos] = values[f * n_bins + threadIdx];
    }
  });
}

//---------------------------------------------------------------------------
// Split scoring
//---------------------------------------------------------------------------

// GBRL's cosine score is
//   (sum_L g.m_L + sum_R g.m_R) / sqrt(n_L |m_L|^2 + n_R |m_R|^2)
// where m is the mean gradient of a side. As sum g.m = |sum g|^2 / n, it equals
// sqrt(|S_L|^2/n_L + |S_R|^2/n_R), so a second pass over the samples to
// accumulate the dot products is not needed. Only non-root greedy nodes
// subtract the parent score; oblivious trees sum raw scores across a level.
inline
float cosine_gain(const float* left, const float* right,
                  const float n_left, const float n_right, const int n_outputs,
                  bool greedy, bool subtract_parent)
{
  float l = 0.f, r = 0.f, p = 0.f;
  for (int d = 0; d < n_outputs; d++) {
    const float s = left[d] + right[d];
    l += left[d] * left[d];
    r += right[d] * right[d];
    p += s * s;
  }
  const float norm = (n_left > 0.f ? l / n_left : 0.f) + (n_right > 0.f ? r / n_right : 0.f);
  // GBRL rejects an undefined cosine in greedy mode. An empty oblivious
  // node instead contributes zero to the shared split.
  if (norm == 0.f) return greedy ? INVALID_GAIN : 0.f;
  return sycl::sqrt(norm) - (subtract_parent ? sycl::sqrt(p / (n_left + n_right)) : 0.f);
}

// Method 1 (greedy trees): every (sample, candidate) pair is a work item that
// atomically adds its gradient to the left or right sum of the candidate.
// sums:   [node][candidate][side][output]
// counts: [node][candidate][side]
inline void split_sum_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                             const float* __restrict__ obs,
                             const float* __restrict__ grads,
                             const int* __restrict__ samples,
                             const int* __restrict__ sample_node,
                             const int* __restrict__ cand_feature,
                             const float* __restrict__ cand_value,
                             const int n_samples, const int n_candidates,
                             const int n_outputs,
                             float* __restrict__ sums,
                             int* __restrict__ counts)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const size_t n_items = (size_t)n_samples * n_candidates;
    const size_t stride = item.get_group_range(0) * item.get_local_range(0);
    for (size_t i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
         i < n_items; i += stride) {
      const int pos = i / n_candidates;
      const int c = i % n_candidates;
      const int node = sample_node[pos];
      if (node < 0) continue; // the sample is already in a leaf

      const int s = samples[pos];
      const int side = obs[s + (size_t)n_samples * cand_feature[c]] > cand_value[c];
      const size_t slot = ((size_t)node * n_candidates + c) * 2 + side;
      for (int d = 0; d < n_outputs; d++)
        atomicAdd(&sums[slot * n_outputs + d], grads[(size_t)s * n_outputs + d]);
      atomicAdd(&counts[slot], 1);
    }
  });
}

inline void split_gain_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                              const float* __restrict__ sums,
                              const int* __restrict__ counts,
                              const int n_scores, const int n_outputs, const int depth,
                              const int min_data_in_leaf,
                              float* __restrict__ gains)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (i < n_scores) {
      const int l = counts[2*i], r = counts[2*i+1];
      const float* s = sums + (size_t)i * 2 * n_outputs;
      gains[i] = (l < min_data_in_leaf || r < min_data_in_leaf) ? INVALID_GAIN :
                 cosine_gain(s, s + n_outputs, l, r, n_outputs, true, depth > 0);
    }
  });
}

// Method 2 (oblivious trees): one block per (node, candidate) pair. Threads
// accumulate private sums in shared memory, followed by a tree reduction.
// Shared memory per thread: [left sums | right sums | left count | right count]
inline void split_reduce_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                                const float* __restrict__ obs,
                                const float* __restrict__ grads,
                                const int* __restrict__ samples,
                                const int* __restrict__ node_start,
                                const int* __restrict__ node_count,
                                const int* __restrict__ cand_feature,
                                const float* __restrict__ cand_value,
                                const int n_samples, const int n_candidates,
                                const int n_outputs,
                                const int min_data_in_leaf,
                                float* __restrict__ gains)
{
  const int width = 2 * n_outputs + 2;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> s_data(sycl::range<1>((size_t)n_threads * width), cgh);
    cgh.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
      const int blockIdx = item.get_group(0);
      const int threadIdx = item.get_local_id(0);
      const int blockDim = item.get_local_range(0);
      const int node = blockIdx / n_candidates;
      const int c = blockIdx % n_candidates;
      float* acc = s_data.get_multi_ptr<sycl::access::decorated::no>().get() + threadIdx * width;
      for (int d = 0; d < width; d++) acc[d] = 0.f;

      const float* feature = obs + (size_t)n_samples * cand_feature[c];
      const float threshold = cand_value[c];
      const int* node_samples = samples + node_start[node];
      const int count = node_count[node];

      for (int i = threadIdx; i < count; i += blockDim) {
        const int s = node_samples[i];
        const int side = feature[s] > threshold;
        float* sum = acc + side * n_outputs;
        for (int d = 0; d < n_outputs; d++) sum[d] += grads[(size_t)s * n_outputs + d];
        acc[2 * n_outputs + side] += 1.f;
      }
      sycl::group_barrier(item.get_group());

      for (int offset = blockDim / 2; offset > 0; offset >>= 1) {
        if (threadIdx < offset) {
          const float* other = acc + offset * width;
          for (int d = 0; d < width; d++) acc[d] += other[d];
        }
        sycl::group_barrier(item.get_group());
      }

      if (threadIdx == 0) {
        const float l = acc[2 * n_outputs], r = acc[2 * n_outputs + 1];
        gains[blockIdx] = (l < min_data_in_leaf || r < min_data_in_leaf) ? INVALID_GAIN :
                          cosine_gain(acc, acc + n_outputs, l, r, n_outputs, false, false);
      }
    });
  });
}

// An oblivious tree shares one split per level: add the gains of all nodes.
inline void sum_gains_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                             float* __restrict__ gains,
                             const int n_nodes, const int n_candidates)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int c = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (c < n_candidates) {
      float sum = 0.f;
      for (int i = 0; i < n_nodes; i++) sum += gains[(size_t)i * n_candidates + c];
      gains[c] = sum;
    }
  });
}

// One block per node. Ties are resolved to the lowest candidate index.
inline void best_split_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                              const float* __restrict__ gains,
                              const int* __restrict__ paths, const int depth, const int n_candidates,
                              int* __restrict__ best_index,
                              float* __restrict__ best_gain)
{
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> s_gain(sycl::range<1>(n_threads), cgh);
    sycl::local_accessor<int, 1> s_index(sycl::range<1>(n_threads), cgh);
    cgh.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
      const int blockIdx = item.get_group(0);
      const int t = item.get_local_id(0);
      const int blockDim = item.get_local_range(0);
      const float* g = gains + (size_t)blockIdx * n_candidates;

      float best = INVALID_GAIN;
      int index = -1;
      for (int c = t; c < n_candidates; c += blockDim) {
        if (g[c] <= best) continue;
        // With min_data_in_leaf == 0 a zero-gain split is legal, but a
        // threshold already used on this path cannot be selected again.
        bool used = false;
        for (int l = 0; l < depth; l++)
          if (paths[blockIdx * depth + l] == c) used = true;
        if (!used) { best = g[c]; index = c; }
      }
      s_gain[t] = best;
      s_index[t] = index;
      sycl::group_barrier(item.get_group());

      for (int offset = blockDim / 2; offset > 0; offset >>= 1) {
        if (t < offset) {
          const float other = s_gain[t + offset];
          if (other > s_gain[t] || (other == s_gain[t] && s_index[t + offset] < s_index[t])) {
            s_gain[t] = other;
            s_index[t] = s_index[t + offset];
          }
        }
        sycl::group_barrier(item.get_group());
      }
      if (t == 0) {
        best_index[blockIdx] = s_index[0];
        best_gain[blockIdx] = s_gain[0];
      }
    });
  });
}

//---------------------------------------------------------------------------
// Tree construction
//---------------------------------------------------------------------------

// Split the sample range of every node in two: left children grow from the
// front of the range and right children from the back.
// node_split: chosen candidate; node_child: index of the left child or -1
inline void partition_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                             const float* __restrict__ obs,
                             const int* __restrict__ samples,
                             const int* __restrict__ sample_node,
                             const int* __restrict__ node_start,
                             const int* __restrict__ node_count,
                             const int* __restrict__ node_split,
                             const int* __restrict__ node_child,
                             const int* __restrict__ cand_feature,
                             const float* __restrict__ cand_value,
                             const int n_samples,
                             int* __restrict__ counters,
                             int* __restrict__ new_samples,
                             int* __restrict__ new_sample_node)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int pos = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (pos >= n_samples) return;

    const int s = samples[pos];
    const int node = sample_node[pos];
    if (node < 0 || node_child[node] < 0) {
      new_samples[pos] = s;
      new_sample_node[pos] = -1;
      return;
    }
    const int c = node_split[node];
    const int side = obs[s + (size_t)n_samples * cand_feature[c]] > cand_value[c];
    const int k = atomicAdd(&counters[2 * node + side], 1);
    const int p = side ? node_start[node] + node_count[node] - 1 - k : node_start[node] + k;
    new_samples[p] = s;
    new_sample_node[p] = node_child[node] + side;
  });
}

// One block per (leaf, output): the leaf value is the mean gradient.
inline void leaf_value_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                              const float* __restrict__ grads,
                              const int* __restrict__ samples,
                              const int* __restrict__ leaf_start,
                              const int* __restrict__ leaf_count,
                              const int n_outputs,
                              float* __restrict__ leaf_values)
{
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> s_sum(sycl::range<1>(n_threads), cgh);
    cgh.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
      const int blockIdx = item.get_group(0);
      const int threadIdx = item.get_local_id(0);
      const int blockDim = item.get_local_range(0);
      const int leaf = blockIdx / n_outputs;
      const int d = blockIdx % n_outputs;
      const int* leaf_samples = samples + leaf_start[leaf];
      const int count = leaf_count[leaf];

      float sum = 0.f;
      for (int i = threadIdx; i < count; i += blockDim)
        sum += grads[(size_t)leaf_samples[i] * n_outputs + d];
      s_sum[threadIdx] = sum;
      sycl::group_barrier(item.get_group());
      for (int offset = blockDim / 2; offset > 0; offset >>= 1) {
        if (threadIdx < offset) s_sum[threadIdx] += s_sum[threadIdx + offset];
        sycl::group_barrier(item.get_group());
      }
      if (threadIdx == 0)
        leaf_values[blockIdx] = count > 0 ? s_sum[0] / count : 0.f;
    });
  });
}

// Start each prediction pass at the fitted per-output bias, even for repeated trees.
inline void init_predictions_kernel(sycl::queue &q, const float* __restrict__ bias,
                                    const int n_outputs, const size_t size, float* __restrict__ preds)
{
  q.parallel_for(sycl::range<1>(size), [=](sycl::id<1> i) {
    preds[i[0]] = bias[i[0] % n_outputs];
  });
}

// Gradient of the squared error loss
inline void gradient_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                            const float* __restrict__ preds,
                            const float* __restrict__ targets,
                            const int size,
                            float* __restrict__ grads)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int i = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
    if (i < size) grads[i] = preds[i] - targets[i];
  });
}

//---------------------------------------------------------------------------
// Prediction
//---------------------------------------------------------------------------

// Greedy trees: one block per leaf. A sample belongs to the leaf when it
// satisfies all conditions on the path from the root.
inline void predict_greedy_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                                  const float* __restrict__ obs,
                                  const int* __restrict__ depths,
                                  const int* __restrict__ features,
                                  const float* __restrict__ thresholds,
                                  const unsigned char* __restrict__ directions,
                                  const float* __restrict__ leaf_values,
                                  const int n_samples, const int n_features,
                                  const int n_outputs, const int max_depth,
                                  const float lr,
                                  float* __restrict__ preds)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int blockIdx = item.get_group(0);
    const int blockDim = item.get_local_range(0);
    const size_t cond = (size_t)blockIdx * max_depth;
    const float* value = leaf_values + (size_t)blockIdx * n_outputs;
    const int depth = depths[blockIdx];

    for (int s = item.get_local_id(0); s < n_samples; s += blockDim) {
      const float* x = obs + (size_t)s * n_features;
      bool passed = true;
      for (int l = depth - 1; l >= 0 && passed; l--)
        passed = (x[features[cond + l]] > thresholds[cond + l]) == (directions[cond + l] != 0);
      if (passed)
        for (int d = 0; d < n_outputs; d++)
          atomicAdd(&preds[(size_t)s * n_outputs + d], -lr * value[d]);
    }
  });
}

// Oblivious trees: one block per tree. The decisions of all levels form the
// index of the leaf; the root is the most significant bit.
inline void predict_oblivious_kernel(sycl::queue &q, const int n_blocks, const int n_threads,
                                     const float* __restrict__ obs,
                                     const int* __restrict__ depths,
                                     const int* __restrict__ features,
                                     const float* __restrict__ thresholds,
                                     const int* __restrict__ first_leaf,
                                     const float* __restrict__ leaf_values,
                                     const int n_samples, const int n_features,
                                     const int n_outputs, const int max_depth,
                                     const float lr,
                                     float* __restrict__ preds)
{
  q.parallel_for(grid(n_blocks, n_threads), [=](sycl::nd_item<1> item) {
    const int blockIdx = item.get_group(0);
    const int blockDim = item.get_local_range(0);
    const size_t cond = (size_t)blockIdx * max_depth;
    const int depth = depths[blockIdx];
    const int first = first_leaf[blockIdx];

    for (int s = item.get_local_id(0); s < n_samples; s += blockDim) {
      const float* x = obs + (size_t)s * n_features;
      int leaf = 0;
      for (int l = 0; l < depth; l++)
        leaf = (leaf << 1) | (x[features[cond + l]] > thresholds[cond + l]);
      const float* value = leaf_values + (size_t)(first + leaf) * n_outputs;
      for (int d = 0; d < n_outputs; d++)
        atomicAdd(&preds[(size_t)s * n_outputs + d], -lr * value[d]);
    }
  });
}

#endif
