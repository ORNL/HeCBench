// Inputs, CPU reference and verification shared by all programming models.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

// Largest work-group. The local memory kernel uses one work-item per n-gram
// position, so it only runs when all positions fit in one work-group.
constexpr int kMaxGroupSize = 1024;
constexpr int kMaxNgramSize = 16;

template <typename T>
inline const char *type_name() {
  if constexpr (sizeof(T) == 2) return "half";
  else if constexpr (sizeof(T) == 4) return "float";
  else return "double";
}

// Value assigned to a banned token: -65504 for half, -FLT_MAX for float,
// -DBL_MAX for double.
template <typename T>
inline T banned_value() {
  if constexpr (sizeof(T) == 2) {
    const uint16_t bits = 0xfbff;  // -65504.0 in IEEE 754 binary16
    T value;
    std::memcpy((void *)&value, &bits, sizeof(T));
    return value;
  } else {
    return -std::numeric_limits<T>::max();
  }
}

struct Params {
  int num_sequences;  // batch size * beam size
  int length;         // tokens generated so far in each sequence
  int vocab_size;
  int ngram_size;
  int repeat;
  // Number of n-grams in a sequence
  int positions() const { return length - ngram_size + 1; }
};

inline Params parse_arguments(int argc, char *argv[]) {
  if (argc != 6) {
    printf("Usage: %s <number of sequences> <sequence length> "
           "<vocabulary size> <n-gram size> <repeat>\n", argv[0]);
    exit(1);
  }
  const Params p = {atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]),
                    atoi(argv[5])};
  if (p.num_sequences <= 0 || p.vocab_size <= 0 || p.repeat <= 0 ||
      p.ngram_size <= 0 || p.ngram_size > kMaxNgramSize ||
      p.length < p.ngram_size) {
    printf("The arguments must be positive, with n-gram size <= %d and "
           "n-gram size <= sequence length\n", kMaxNgramSize);
    exit(1);
  }
  return p;
}

// Random tokens and log-probabilities. The last n - 1 tokens of each sequence
// are copied to a few earlier places so that there are n-grams to ban.
template <typename T>
inline void make_inputs(const Params &p, std::vector<int> &tokens,
                        std::vector<T> &lprobs) {
  std::mt19937 gen(19937);
  tokens.resize((size_t)p.num_sequences * p.length);
  lprobs.resize((size_t)p.num_sequences * p.vocab_size);
  for (auto &t : tokens) t = gen() % p.vocab_size;
  for (auto &l : lprobs) {
    if constexpr (sizeof(T) == 2) {
      // Negative finite binary16 values in [-16, -1]
      const uint16_t bits = 0xbc00 | (gen() & 0x0fff);
      std::memcpy((void *)&l, &bits, sizeof(T));
    } else {
      l = static_cast<T>(-20.0 * (gen() / 4294967296.0));
    }
  }
  const int suffix = p.ngram_size - 1;
  for (int s = 0; s < p.num_sequences; s++) {
    int *sequence = &tokens[(size_t)s * p.length];
    const int limit = p.length - 2 * suffix;
    for (int k = 0; k < 4 && limit > 0; k++)
      std::copy_n(sequence + p.length - suffix, suffix, sequence + gen() % limit);
  }
}

// Ban every token that would complete an n-gram already in the sequence
template <typename T>
inline std::vector<T> reference(const Params &p, const std::vector<int> &tokens,
                                const std::vector<T> &lprobs) {
  std::vector<T> output = lprobs;
  const T banned = banned_value<T>();
  const int suffix = p.ngram_size - 1;
  for (int s = 0; s < p.num_sequences; s++) {
    const auto begin = tokens.begin() + (size_t)s * p.length;
    const auto end = begin + p.length;
    for (auto next = begin + suffix; next != end; ++next)
      if (std::equal(next - suffix, next, end - suffix))
        output[(size_t)s * p.vocab_size + *next] = banned;
  }
  size_t count = 0;
  for (const auto &v : output)
    if (std::memcmp(&v, &banned, sizeof(T)) == 0) count++;
  printf("Banned tokens (%s): %zu\n", type_name<T>(), count);
  return output;
}

// The kernels only copy or overwrite values, so the match must be exact.
template <typename T>
inline bool verify(const char *kernel, const std::vector<T> &output,
                   const std::vector<T> &expected) {
  const bool ok = output.size() == expected.size() &&
                  std::memcmp(output.data(), expected.data(),
                              output.size() * sizeof(T)) == 0;
  printf("%s memory kernel (%s): %s\n", kernel, type_name<T>(),
         ok ? "match" : "mismatch");
  return ok;
}

template <typename T>
inline void report_time(const char *kernel, double nanoseconds, int repeat) {
  printf("Average execution time of the %s memory kernel (%s): %f (us)\n",
         kernel, type_name<T>(), nanoseconds * 1e-3 / repeat);
}
