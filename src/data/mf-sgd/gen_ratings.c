/*
 * Generate a synthetic rating matrix in the binary format read by mf-sgd:
 * a sequence of records (int user, int item, float rating), 12 bytes each,
 * written in host byte order.
 *
 *   gen_ratings <users> <items> <ratings> <seed> <output file>
 *
 * The matrix mimics the structure of the Netflix Prize data, which cannot be
 * redistributed: ratings are integers from 1 to 5 that come from a low-rank
 * (rank 8) model plus noise, and both users and items are drawn from a skewed
 * distribution so that a few of them have many ratings. The same (user, item)
 * pair can occur more than once. The generator uses integer arithmetic and
 * IEEE double add, multiply and square root only, so the file does not depend
 * on the C library (build without floating-point contraction, -ffp-contract=off).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define RANK 8

static uint64_t rng_state;

/* splitmix64: also used to derive the latent factors of a user or item */
static uint64_t mix(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static uint64_t next(void) {
  rng_state += 0x9e3779b97f4a7c15ULL;
  return mix(rng_state - 0x9e3779b97f4a7c15ULL);
}

/* uniform in [0, 1) with 53 random bits */
static double uniform(void) {
  return (double)(next() >> 11) * (1.0 / 9007199254740992.0);
}

/* factor j of the entity with the given salt and index: uniform in [-1, 1) */
static double factor(uint64_t salt, uint32_t idx, int j) {
  uint64_t h = mix(salt ^ ((uint64_t)idx << 8) ^ (uint64_t)j);
  return (double)(h >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

/* index in [0, n) with a skew towards small values: u^1.25 (mild, for users)
   or u^1.5 (stronger, for items), with u uniform in [0, 1) */
static uint32_t skewed(uint32_t n, int items) {
  double u = uniform();
  double s = sqrt(u);
  double p = items ? u * s : u * sqrt(s);
  uint32_t i = (uint32_t)((double)n * p);
  return i < n ? i : n - 1;
}

int main(int argc, char **argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: %s users items ratings seed output\n", argv[0]);
    return 1;
  }
  long long users = atoll(argv[1]), items = atoll(argv[2]);
  long long ratings = atoll(argv[3]);
  if (users < 1 || items < 1 || ratings < 1 || users > 2000000000LL ||
      items > 2000000000LL) {
    fprintf(stderr, "invalid sizes\n");
    return 1;
  }
  rng_state = mix((uint64_t)atoll(argv[4]));
  FILE *f = fopen(argv[5], "wb");
  if (!f) {
    perror(argv[5]);
    return 1;
  }

  struct { int32_t u, v; float r; } *buf;
  const size_t chunk = 1 << 20;
  buf = malloc(chunk * sizeof *buf);
  if (!buf) return 1;

  for (long long done = 0; done < ratings;) {
    size_t n = (ratings - done) < (long long)chunk ? (size_t)(ratings - done) : chunk;
    for (size_t k = 0; k < n; k++) {
      /* shuffle the skew over the id range so that the popular users and
         items are not all the lowest ids */
      uint32_t u = (uint32_t)(mix(skewed((uint32_t)users, 0) ^ 0x1234567ULL) % (uint64_t)users);
      uint32_t v = (uint32_t)(mix(skewed((uint32_t)items, 1) ^ 0x7654321ULL) % (uint64_t)items);
      double dot = 0.0;
      for (int j = 0; j < RANK; j++)
        dot += factor(0x75736572ULL, u, j) * factor(0x6974656dULL, v, j);
      /* mean 3.6, spread of the low-rank part ~0.9, noise in [-0.5, 0.5) */
      double x = 3.6 + 1.6 * dot + (uniform() - 0.5);
      int r = (int)(x + 0.5);
      if (x < 0.5) r = 1;  /* also avoids truncation of negatives */
      if (r < 1) r = 1;
      if (r > 5) r = 5;
      buf[k].u = (int32_t)u;
      buf[k].v = (int32_t)v;
      buf[k].r = (float)r;
    }
    if (fwrite(buf, sizeof *buf, n, f) != n) {
      perror("fwrite");
      return 1;
    }
    done += (long long)n;
  }
  free(buf);
  return fclose(f) ? 1 : 0;
}
