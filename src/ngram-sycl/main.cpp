/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Adapted for HeCBench from MindSpore's no_repeat_ngram_impl.cu. Changes: each
 * work-group handles one sequence instead of looping over several, which
 * upstream does without a barrier between them; the local memory kernel is
 * limited to 1024 positions; tokens are int.
 *
 * No-repeat n-gram: ban every next token that would complete an n-gram already
 * present in the generated sequence. Each work-group handles one sequence, and
 * each work-item compares the n - 1 tokens at its position with the last n - 1
 * tokens. Work-items that ban the same token store the same value.
 */

#include <chrono>
#include <cstdio>
#include <vector>
#include <sycl/sycl.hpp>

#include "../include/sycl_enqueue.h"
#include "../ngram-cuda/reference.h"

// The kernels capture the work-group size instead of calling get_local_range().
// On AMD GPUs, DPC++ reads the latter from the dispatch packet, which costs
// several microseconds per launch.

// One work-item per position; the sequence is first copied to local memory.
template <typename T>
void ngram_local(sycl::queue &q, const int num_sequences, const int *tokens,
                 T *output, const int length, const int vocab_size,
                 const int ngram_size, const T banned) {
  const size_t group_size = length - ngram_size + 1;
  submit(q, [&](sycl::handler &h) {
    sycl::local_accessor<int, 1> local_tokens(sycl::range<1>(length), h);
    nd_launch(h, sycl::nd_range<1>(num_sequences * group_size, group_size),
              [=](sycl::nd_item<1> item) {
      const int positions = group_size;
      const int position = item.get_local_id(0);
      const int *sequence = tokens + item.get_group(0) * length;
      T *row = output + item.get_group(0) * vocab_size;

      local_tokens[position] = sequence[position];
      // The last work-item also copies the tokens after the last position.
      if (position == positions - 1)
        for (int i = positions; i < length; i++) local_tokens[i] = sequence[i];
      sycl::group_barrier(item.get_group());

      bool match = true;
      for (int i = 0; i < ngram_size - 1; i++) {
        if (local_tokens[position + i] != local_tokens[positions + i]) {
          match = false;
          break;
        }
      }
      if (match) row[local_tokens[position + ngram_size - 1]] = banned;
    });
  });
}

// Work-items stride over the positions and read the tokens from global memory.
template <typename T>
void ngram_global(sycl::queue &q, const int num_sequences, const int *tokens,
                  T *output, const int length, const int vocab_size,
                  const int ngram_size, const T banned) {
  const size_t group_size = std::min(length - ngram_size + 1, kMaxGroupSize);
  submit(q, [&](sycl::handler &h) {
    nd_launch(h, sycl::nd_range<1>(num_sequences * group_size, group_size),
              [=](sycl::nd_item<1> item) {
      const int positions = length - ngram_size + 1;
      const int *sequence = tokens + item.get_group(0) * length;
      T *row = output + item.get_group(0) * vocab_size;

      for (int position = item.get_local_id(0); position < positions;
           position += group_size) {
        bool match = true;
        for (int i = 0; i < ngram_size - 1; i++) {
          if (sequence[position + i] != sequence[positions + i]) {
            match = false;
            break;
          }
        }
        if (match) row[sequence[position + ngram_size - 1]] = banned;
      }
    });
  });
}

// Verify one kernel, then time it. Banning is idempotent, so the repeated
// launches do the same work without restoring the output.
template <typename T, typename Launch>
bool run(sycl::queue &q, const char *name, Launch launch, const Params &p,
         const T *d_lprobs, T *d_output, const std::vector<T> &expected) {
  const size_t bytes = expected.size() * sizeof(T);
  q.memcpy(d_output, d_lprobs, bytes);
  launch();
  std::vector<T> output(expected.size());
  q.memcpy(output.data(), d_output, bytes).wait();
  const bool ok = verify(name, output, expected);

  q.wait();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < p.repeat; i++) launch();
  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  report_time<T>(name, time, p.repeat);
  return ok;
}

template <typename T>
bool run_type(sycl::queue &q, const Params &p) {
  std::vector<int> tokens;
  std::vector<T> lprobs;
  make_inputs(p, tokens, lprobs);
  const std::vector<T> expected = reference(p, tokens, lprobs);
  const T banned = banned_value<T>();

  int *d_tokens = sycl::malloc_device<int>(tokens.size(), q);
  T *d_lprobs = sycl::malloc_device<T>(lprobs.size(), q);
  T *d_output = sycl::malloc_device<T>(lprobs.size(), q);
  q.memcpy(d_tokens, tokens.data(), tokens.size() * sizeof(int));
  q.memcpy(d_lprobs, lprobs.data(), lprobs.size() * sizeof(T));

  bool ok = true;
  if (p.positions() <= kMaxGroupSize) {
    ok &= run(q, "local", [&]() {
      ngram_local<T>(q, p.num_sequences, d_tokens, d_output, p.length,
                     p.vocab_size, p.ngram_size, banned);
    }, p, d_lprobs, d_output, expected);
  }
  ok &= run(q, "global", [&]() {
    ngram_global<T>(q, p.num_sequences, d_tokens, d_output, p.length,
                    p.vocab_size, p.ngram_size, banned);
  }, p, d_lprobs, d_output, expected);

  q.wait();
  sycl::free(d_tokens, q);
  sycl::free(d_lprobs, q);
  sycl::free(d_output, q);
  return ok;
}

int main(int argc, char *argv[]) {
  const Params p = parse_arguments(argc, argv);

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  bool ok = true;
  if (q.get_device().has(sycl::aspect::fp16))
    ok &= run_type<sycl::half>(q, p);
  else
    printf("The device does not support half precision; skipped\n");
  ok &= run_type<float>(q, p);
  if (q.get_device().has(sycl::aspect::fp64))
    ok &= run_type<double>(q, p);
  else
    printf("The device does not support double precision; skipped\n");
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
