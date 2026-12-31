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
 * team handles one sequence instead of looping over several, which upstream
 * does without a barrier between them; the local memory kernel is limited to
 * 1024 positions; tokens are int.
 *
 * No-repeat n-gram: ban every next token that would complete an n-gram already
 * present in the generated sequence. Each team handles one sequence, and each
 * iteration compares the n - 1 tokens at its position with the last n - 1
 * tokens. Threads that ban the same token store the same value.
 */

#include <chrono>
#include <cstdio>
#include <vector>
#include <omp.h>

#include "../ngram-cuda/reference.h"

// The sequence is first copied to team-local memory. Worksharing loops replace
// the one-thread-per-position mapping, since a team may get fewer threads.
template <typename T>
void ngram_local(const int num_sequences, const int *tokens, T *output,
                 const int length, const int vocab_size, const int ngram_size,
                 const T banned) {
  const int positions = length - ngram_size + 1;
  #pragma omp target teams distribute num_teams(num_sequences) thread_limit(kMaxGroupSize)
  for (int s = 0; s < num_sequences; s++) {
    int local_tokens[kMaxGroupSize + kMaxNgramSize];
    const int *sequence = tokens + (size_t)s * length;
    T *row = output + (size_t)s * vocab_size;

    #pragma omp parallel shared(local_tokens)
    {
      // The implicit barrier ends the copy before the comparisons.
      #pragma omp for schedule(static, 1)
      for (int i = 0; i < length; i++) local_tokens[i] = sequence[i];

      #pragma omp for schedule(static, 1)
      for (int position = 0; position < positions; position++) {
        bool match = true;
        for (int i = 0; i < ngram_size - 1; i++) {
          if (local_tokens[position + i] != local_tokens[positions + i]) {
            match = false;
            break;
          }
        }
        if (match) row[local_tokens[position + ngram_size - 1]] = banned;
      }
    }
  }
}

// Threads stride over the positions and read the tokens from global memory.
template <typename T>
void ngram_global(const int num_sequences, const int *tokens, T *output,
                  const int length, const int vocab_size, const int ngram_size,
                  const T banned) {
  const int positions = length - ngram_size + 1;
  #pragma omp target teams distribute num_teams(num_sequences) thread_limit(kMaxGroupSize)
  for (int s = 0; s < num_sequences; s++) {
    const int *sequence = tokens + (size_t)s * length;
    T *row = output + (size_t)s * vocab_size;

    #pragma omp parallel for schedule(static, 1)
    for (int position = 0; position < positions; position++) {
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
}

// Verify one kernel, then time it. Banning is idempotent, so the repeated
// launches do the same work without restoring the output.
template <typename T, typename Launch>
bool run(const char *name, Launch launch, const Params &p, const T *d_lprobs,
         std::vector<T> &output, const std::vector<T> &expected) {
  const size_t size = expected.size();
  T *d_output = output.data();
  #pragma omp target teams distribute parallel for
  for (size_t i = 0; i < size; i++) d_output[i] = d_lprobs[i];
  launch();
  #pragma omp target update from(d_output[0:size])
  const bool ok = verify(name, output, expected);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < p.repeat; i++) launch();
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

  std::vector<T> output(lprobs.size());
  const size_t num_tokens = tokens.size();
  const size_t size = lprobs.size();
  const int *d_tokens = tokens.data();
  const T *d_lprobs = lprobs.data();
  T *d_output = output.data();
  bool ok = true;

  #pragma omp target data map(to: d_tokens[0:num_tokens], d_lprobs[0:size]) \
                          map(alloc: d_output[0:size])
  {
    if (p.positions() <= kMaxGroupSize) {
      ok &= run("local", [&]() {
        ngram_local<T>(p.num_sequences, d_tokens, d_output, p.length,
                       p.vocab_size, p.ngram_size, banned);
      }, p, d_lprobs, output, expected);
    }
    ok &= run("global", [&]() {
      ngram_global<T>(p.num_sequences, d_tokens, d_output, p.length,
                      p.vocab_size, p.ngram_size, banned);
    }, p, d_lprobs, output, expected);
  }
  return ok;
}

int main(int argc, char *argv[]) {
  const Params p = parse_arguments(argc, argv);
  // uint16_t carries IEEE 754 binary16 bit patterns portably across OpenMP compilers.
  bool ok = run_type<uint16_t>(p);
  ok &= run_type<float>(p);
  ok &= run_type<double>(p);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
