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
 * block handles one sequence instead of looping over several, which upstream
 * does without a barrier between them; the local memory kernel is limited to
 * 1024 positions; tokens are int.
 *
 * No-repeat n-gram: ban every next token that would complete an n-gram already
 * present in the generated sequence. Each block handles one sequence, and each
 * thread compares the n - 1 tokens at its position with the last n - 1 tokens.
 * Threads that ban the same token store the same value.
 */

#include <chrono>
#include <cstdio>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "../ngram-cuda/reference.h"

// The kernels take the block size as an argument instead of reading blockDim, to
// match the SYCL version.

// One thread per position; the sequence is first copied to shared memory.
template <typename T>
__global__ void ngram_local(const int *__restrict__ tokens,
                            T *__restrict__ output, const int length,
                            const int vocab_size, const int ngram_size,
                            const T banned, const int group_size) {
  extern __shared__ int local_tokens[];
  const int positions = group_size;
  const int position = threadIdx.x;
  const int *sequence = tokens + (size_t)blockIdx.x * length;
  T *row = output + (size_t)blockIdx.x * vocab_size;

  local_tokens[position] = sequence[position];
  // The last thread also copies the tokens after the last position.
  if (position == positions - 1)
    for (int i = positions; i < length; i++) local_tokens[i] = sequence[i];
  __syncthreads();

  bool match = true;
  for (int i = 0; i < ngram_size - 1; i++) {
    if (local_tokens[position + i] != local_tokens[positions + i]) {
      match = false;
      break;
    }
  }
  if (match) row[local_tokens[position + ngram_size - 1]] = banned;
}

// Threads stride over the positions and read the tokens from global memory.
template <typename T>
__global__ void ngram_global(const int *__restrict__ tokens,
                             T *__restrict__ output, const int length,
                             const int vocab_size, const int ngram_size,
                             const T banned, const int group_size) {
  const int positions = length - ngram_size + 1;
  const int *sequence = tokens + (size_t)blockIdx.x * length;
  T *row = output + (size_t)blockIdx.x * vocab_size;

  for (int position = threadIdx.x; position < positions; position += group_size) {
    bool match = true;
    for (int i = 0; i < ngram_size - 1; i++) {
      if (sequence[position + i] != sequence[positions + i]) {
        match = false;
        break;
      }
    }
    if (match) row[sequence[position + ngram_size - 1]] = banned;
  }
}

// Verify one kernel, then time it. Banning is idempotent, so the repeated
// launches do the same work without restoring the output.
template <typename T, typename Launch>
bool run(const char *name, Launch launch, const Params &p, const T *d_lprobs,
         T *d_output, const std::vector<T> &expected) {
  const size_t bytes = expected.size() * sizeof(T);
  hipMemcpy(d_output, d_lprobs, bytes, hipMemcpyDeviceToDevice);
  launch();
  std::vector<T> output(expected.size());
  hipMemcpy(output.data(), d_output, bytes, hipMemcpyDeviceToHost);
  const bool ok = verify(name, output, expected);

  hipDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < p.repeat; i++) launch();
  hipDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  report_time<T>(name, time, p.repeat);
  return ok;
}

template <typename T>
bool run_type(const Params &p) {
  std::vector<int> tokens;
  std::vector<T> lprobs;
  make_inputs(p, tokens, lprobs);
  const std::vector<T> expected = reference(p, tokens, lprobs);
  const T banned = banned_value<T>();

  int *d_tokens;
  T *d_lprobs, *d_output;
  hipMalloc(&d_tokens, tokens.size() * sizeof(int));
  hipMalloc(&d_lprobs, lprobs.size() * sizeof(T));
  hipMalloc(&d_output, lprobs.size() * sizeof(T));
  hipMemcpy(d_tokens, tokens.data(), tokens.size() * sizeof(int), hipMemcpyHostToDevice);
  hipMemcpy(d_lprobs, lprobs.data(), lprobs.size() * sizeof(T), hipMemcpyHostToDevice);

  bool ok = true;
  if (p.positions() <= kMaxGroupSize) {
    ok &= run("local", [&]() {
      const int group_size = p.positions();
      ngram_local<T><<<p.num_sequences, group_size, p.length * sizeof(int)>>>(
          d_tokens, d_output, p.length, p.vocab_size, p.ngram_size, banned,
          group_size);
    }, p, d_lprobs, d_output, expected);
  }
  ok &= run("global", [&]() {
    const int group_size = std::min(p.positions(), kMaxGroupSize);
    ngram_global<T><<<p.num_sequences, group_size>>>(
        d_tokens, d_output, p.length, p.vocab_size, p.ngram_size, banned,
        group_size);
  }, p, d_lprobs, d_output, expected);

  hipFree(d_tokens);
  hipFree(d_lprobs);
  hipFree(d_output);
  return ok;
}

int main(int argc, char *argv[]) {
  const Params p = parse_arguments(argc, argv);
  bool ok = run_type<__half>(p);
  ok &= run_type<float>(p);
  ok &= run_type<double>(p);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
