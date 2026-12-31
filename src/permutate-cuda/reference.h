#ifndef PERMUTATE_REFERENCE_H
#define PERMUTATE_REFERENCE_H

#include <atomic>
#include <thread>
#include "header.h"

/**
 * @brief Generate on the CPU the permutation computed by the GPU thread {$tid}.
 *  - Sattolo's algorithm with an LCG modulo 2^63, of which the lower 32 bits are used
 */
static void reference_shuffle(uint8_t *shuffled, const uint8_t *data, const uint32_t len, const uint32_t tid)
{
  uint64_t seed = 0;
  for (uint32_t i = 0; i < len; i++) {
    shuffled[i] = data[i];
    seed += data[i];
  }
  seed ^= tid;

  for (uint32_t j = len - 1; j > 0; j--) {
    seed = (2806196910506780709ULL * seed + 1) & 0x7FFFFFFFFFFFFFFFULL;
    swap(shuffled[(uint32_t)seed % j], shuffled[j]);
  }
}

/**
 * @brief Repeat the permutation testing on the CPU with the functions used for the original data,
 *        and compare the counters of the 18 tests with those from the GPU.
 *  - The GPU generates the same {$N} permutations in every round, so they are tested once.
 * @return bool: true if all the counters are the same
 */
static bool verify_counters(const uint32_t *counts, const double *results, const double mean, const double median,
                            uint8_t *data, const uint32_t size, const uint32_t len, const uint32_t N)
{
  atomic<uint32_t> next(0);
  atomic<uint32_t> round_counts[54];
  for (auto &c : round_counts) c = 0;

  auto worker = [&]() {
    vector<uint8_t> shuffled(len);
    for (uint32_t tid = next++; tid < N; tid = next++) {
      double r[19];
      reference_shuffle(shuffled.data(), data, len, tid);
      run_tests(r, mean, median, shuffled.data(), size, len);
      for (int t = 0; t < 18; t++) {
        // the excursion test is compared in single precision as in the kernels
        const double a = (t == 0) ? (float)r[t] : r[t];
        const double b = (t == 0) ? (float)results[t] : results[t];
        round_counts[3 * t + (a > b ? 0 : a == b ? 1 : 2)]++;
      }
    }
  };

  vector<thread> threads;
  for (uint32_t i = 0; i < max(1U, thread::hardware_concurrency()); i++)
    threads.emplace_back(worker);
  for (auto &t : threads) t.join();

  // add up the rounds until the original data are ranked by all the tests
  uint32_t expected[54] = { 0, };
  for (uint32_t done = 0; done < 10000; done += N) {
    int num_runtest = 0;
    for (int t = 0; t < 18; t++) {
      uint32_t *c = expected + 3 * t;
      for (int k = 0; k < 3; k++) c[k] += round_counts[3 * t + k];
      if (c[0] + c[1] > 5 && c[1] + c[2] > 5) num_runtest++;
    }
    if (num_runtest == 18) break;
  }

  bool ok = true;
  for (int t = 0; t < 18; t++) {
    const uint32_t *c = counts + 3 * t, *e = expected + 3 * t;
    if (c[0] != e[0] || c[1] != e[1] || c[2] != e[2]) {
      printf("Test %d: the counters are %u %u %u, expected %u %u %u\n", t + 1, c[0], c[1], c[2], e[0], e[1], e[2]);
      ok = false;
    }
  }
  return ok;
}

#endif
