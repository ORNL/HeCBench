#ifndef MEGAKERNEL_REFERENCE_H
#define MEGAKERNEL_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "config.h"

typedef unsigned short bf16_t;

static inline float host_bf16_to_float(bf16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline bf16_t host_float_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}

static inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// values uniformly distributed in [offset - scale, offset + scale]
static void init_bf16(bf16_t *a, size_t n, float offset, float scale, uint64_t seed) {
  for (size_t i = 0; i < n; i++) {
    float r = (float)(splitmix64(seed * 0x100000001b3ull + i) >> 40) * (1.0f / 16777216.0f);
    a[i] = host_float_to_bf16(offset + scale * (2.0f * r - 1.0f));
  }
}

// interleaved rotary embedding: dimensions (2i, 2i+1) share a frequency
static void init_rope(float *rope_cos, float *rope_sin, int max_seq_len) {
  for (int pos = 0; pos < max_seq_len; pos++) {
    for (int d = 0; d < HEAD_DIM; d++) {
      double inv_freq = pow((double)ROPE_THETA, -(double)(d / 2 * 2) / HEAD_DIM);
      rope_cos[pos * HEAD_DIM + d] = (float)cos(pos * inv_freq);
      rope_sin[pos * HEAD_DIM + d] = (float)sin(pos * inv_freq);
    }
  }
}

struct HostModel {
  int num_layers;
  int max_seq_len;
  const bf16_t *qkv_weights;          // [num_layers][QKV_DIM][HIDDEN_DIM]
  const bf16_t *attn_norm_weights;    // [num_layers][HIDDEN_DIM]
  const bf16_t *o_weights;            // [num_layers][HIDDEN_DIM][HIDDEN_DIM]
  const bf16_t *mlp_norm_weights;     // [num_layers][HIDDEN_DIM]
  const bf16_t *up_weights;           // [num_layers][INTERMEDIATE_DIM][HIDDEN_DIM]
  const bf16_t *gate_weights;         // [num_layers][INTERMEDIATE_DIM][HIDDEN_DIM]
  const bf16_t *down_weights;         // [num_layers][HIDDEN_DIM][INTERMEDIATE_DIM]
  const bf16_t *lm_head_norm_weights; // [HIDDEN_DIM]
  const bf16_t *lm_head_weights;      // [VOCAB_SIZE][HIDDEN_DIM]
  const float *rope_cos;              // [max_seq_len][HEAD_DIM]
  const float *rope_sin;              // [max_seq_len][HEAD_DIM]
};

static inline size_t kv_cache_index(int max_seq_len, int layer, int pos, int kv_head, int dim) {
  return (((size_t)layer * max_seq_len + pos) * NUM_KV_HEADS + kv_head) * HEAD_DIM + dim;
}

// The reference evaluates the decode step in double precision, with the bf16
// rounding points of the kernels (the fp32 accumulations of the kernels are
// the only difference).
typedef double real;

// Relative noise added to every matrix-vector product: the kernels accumulate
// in fp32 in a different order, and the difference to an exact sum is of this
// order. It is used to measure how much the bf16 roundings amplify it.
static double noise_eps = 0;
static uint64_t noise_state = 0;

static real dot_bf16(const bf16_t *w, const real *x, int n) {
  real acc = 0;
  for (int i = 0; i < n; i++) acc += (real)host_bf16_to_float(w[i]) * x[i];
  if (noise_eps != 0) {
    noise_state = splitmix64(noise_state);
    acc *= 1 + noise_eps * ((double)(noise_state >> 11) * (1.0 / 4503599627370496.0) - 1.0);
  }
  return acc;
}

static void rms_norm_reference(const bf16_t *x, const bf16_t *w, real *out) {
  real ss = 0;
  for (int i = 0; i < HIDDEN_DIM; i++) {
    real v = host_bf16_to_float(x[i]);
    ss += v * v;
  }
  real scale = 1 / std::sqrt(ss / HIDDEN_DIM + (real)RMS_NORM_EPS);
  for (int i = 0; i < HIDDEN_DIM; i++)
    out[i] = (real)host_bf16_to_float(x[i]) * scale * (real)host_bf16_to_float(w[i]);
}

static inline float round_bf16(double v) {
  return host_bf16_to_float(host_float_to_bf16((float)v));
}

// One decode step at position pos_id. The KV cache holds the keys and values
// of positions [0, pos_id); the new key and value are appended at pos_id.
static void reference(const HostModel &m, int pos_id, bf16_t *k_cache, bf16_t *v_cache,
                      bf16_t *hidden, bf16_t *logits)
{
  const int seq_len = pos_id + 1;
  const real softmax_temp = (real)1 / std::sqrt((real)HEAD_DIM) / std::log((real)2);
  std::vector<real> act(INTERMEDIATE_DIM), qkv(QKV_DIM), attn(HIDDEN_DIM), scores(seq_len);
  std::vector<bf16_t> q(HIDDEN_DIM), silu(INTERMEDIATE_DIM);

  for (int layer = 0; layer < m.num_layers; layer++) {
    // rms norm + qkv matvec + rope + kv cache append
    rms_norm_reference(hidden, m.attn_norm_weights + (size_t)layer * HIDDEN_DIM, act.data());
    for (int r = 0; r < QKV_DIM; r++)
      qkv[r] = dot_bf16(m.qkv_weights + ((size_t)layer * QKV_DIM + r) * HIDDEN_DIM,
                        act.data(), HIDDEN_DIM);
    for (int r = 0; r < QKV_DIM; r++) {
      real val = qkv[r];
      if (r < V_BLK_START * MATVEC_BLOCK_SIZE) {
        const int d = r % HEAD_DIM;
        const real c = m.rope_cos[pos_id * HEAD_DIM + d];
        const real s = m.rope_sin[pos_id * HEAD_DIM + d];
        const real pair = qkv[r ^ 1];
        val = (r & 1) ? val * c + pair * s : val * c - pair * s;
      }
      const bf16_t b = host_float_to_bf16((float)val);
      if (r < K_BLK_START * MATVEC_BLOCK_SIZE) {
        q[r] = b;
      } else if (r < V_BLK_START * MATVEC_BLOCK_SIZE) {
        int i = r - K_BLK_START * MATVEC_BLOCK_SIZE;
        k_cache[kv_cache_index(m.max_seq_len, layer, pos_id, i / HEAD_DIM, i % HEAD_DIM)] = b;
      } else {
        int i = r - V_BLK_START * MATVEC_BLOCK_SIZE;
        v_cache[kv_cache_index(m.max_seq_len, layer, pos_id, i / HEAD_DIM, i % HEAD_DIM)] = b;
      }
    }

    // attention (base-2 softmax with the probabilities rounded to bf16 for
    // the product with the values, as in the kernel)
    for (int h = 0; h < NUM_ATTENTION_HEADS; h++) {
      const int kv_head = h / GQA_RATIO;
      real max_score = -INFINITY;
      for (int t = 0; t < seq_len; t++) {
        const bf16_t *k = k_cache + kv_cache_index(m.max_seq_len, layer, t, kv_head, 0);
        real s = 0;
        for (int d = 0; d < HEAD_DIM; d++)
          s += (real)host_bf16_to_float(q[h * HEAD_DIM + d]) * (real)host_bf16_to_float(k[d]);
        scores[t] = s;
        max_score = std::max(max_score, s);
      }
      real o[HEAD_DIM] = {0};
      real norm = 0;
      for (int t = 0; t < seq_len; t++) {
        const real p = std::exp2((scores[t] - max_score) * softmax_temp);
        const real pb = round_bf16(p);
        const bf16_t *v = v_cache + kv_cache_index(m.max_seq_len, layer, t, kv_head, 0);
        for (int d = 0; d < HEAD_DIM; d++) o[d] += pb * (real)host_bf16_to_float(v[d]);
        norm += p;
      }
      for (int d = 0; d < HEAD_DIM; d++)
        attn[h * HEAD_DIM + d] = round_bf16(o[d] / norm);
    }

    // o_proj + residual
    for (int r = 0; r < HIDDEN_DIM; r++) {
      real out = dot_bf16(m.o_weights + ((size_t)layer * HIDDEN_DIM + r) * HIDDEN_DIM,
                       attn.data(), HIDDEN_DIM);
      hidden[r] = host_float_to_bf16(host_bf16_to_float(hidden[r]) + round_bf16(out));
    }

    // rms norm + up/gate matvec + silu
    rms_norm_reference(hidden, m.mlp_norm_weights + (size_t)layer * HIDDEN_DIM, act.data());
    for (int r = 0; r < INTERMEDIATE_DIM; r++) {
      const size_t off = ((size_t)layer * INTERMEDIATE_DIM + r) * HIDDEN_DIM;
      real up = dot_bf16(m.up_weights + off, act.data(), HIDDEN_DIM);
      real gate = dot_bf16(m.gate_weights + off, act.data(), HIDDEN_DIM);
      silu[r] = host_float_to_bf16((float)(up * (gate / ((real)1 + std::exp(-gate)))));
    }

    // down_proj + residual: the partial results of the reduction columns are
    // added to the hidden states in column order
    for (int i = 0; i < INTERMEDIATE_DIM; i++) act[i] = host_bf16_to_float(silu[i]);
    for (int col = 0; col < DOWN_COL_SPLITS; col++) {
      for (int r = 0; r < HIDDEN_DIM; r++) {
        real out = dot_bf16(m.down_weights + ((size_t)layer * HIDDEN_DIM + r) * INTERMEDIATE_DIM +
                         col * HIDDEN_DIM, act.data() + col * HIDDEN_DIM, HIDDEN_DIM);
        hidden[r] = host_float_to_bf16(host_bf16_to_float(hidden[r]) + round_bf16(out));
      }
    }
  }

  // rms norm + lm head
  rms_norm_reference(hidden, m.lm_head_norm_weights, act.data());
  for (int r = 0; r < VOCAB_SIZE; r++)
    logits[r] = host_float_to_bf16((float)dot_bf16(m.lm_head_weights + (size_t)r * HIDDEN_DIM,
                                                   act.data(), HIDDEN_DIM));
}

// relative L2 error of out with respect to ref
static double rel_l2_error(const bf16_t *out, const bf16_t *ref, size_t n) {
  double err = 0, nrm = 0;
  for (size_t i = 0; i < n; i++) {
    double a = host_bf16_to_float(out[i]), b = host_bf16_to_float(ref[i]);
    if (a != a) return INFINITY;
    err += (a - b) * (a - b);
    nrm += b * b;
  }
  return sqrt(err / nrm);
}

static bool bitwise_equal(const bf16_t *a, const bf16_t *b, size_t n) {
  return memcmp(a, b, n * sizeof(bf16_t)) == 0;
}

#endif
