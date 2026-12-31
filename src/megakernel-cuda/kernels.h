#ifndef MEGAKERNEL_KERNELS_H
#define MEGAKERNEL_KERNELS_H

#include "config.h"

typedef unsigned short bf16_t;

struct Globals {
  // virtual machine
  int *bar;                    // [num_layers][BAR_OPS][BAR_WIDTH]
  const int *instructions;     // [num_workers][num_instructions][INSTRUCTION_WIDTH]
  int *timings;                // [num_workers][num_instructions][TIMING_WIDTH]
  int num_instructions;

  // model weights
  const bf16_t *qkv_weights;
  const bf16_t *attn_norm_weights;
  const bf16_t *o_weights;
  const bf16_t *mlp_norm_weights;
  const bf16_t *up_weights;
  const bf16_t *gate_weights;
  const bf16_t *down_weights;
  const bf16_t *lm_head_norm_weights;
  const bf16_t *lm_head_weights;

  // kv cache: [num_layers][max_seq_len][NUM_KV_HEADS][HEAD_DIM]
  bf16_t *k_cache;
  bf16_t *v_cache;

  const float *rope_cos;
  const float *rope_sin;

  // activation buffers
  bf16_t *hidden_states;
  bf16_t *q_post_rope;
  bf16_t *attn_out;
  float *attn_lse_intermediates;  // [NUM_ATTENTION_HEADS][max_attn_partials]
  float *attn_out_intermediates;  // [NUM_ATTENTION_HEADS][max_attn_partials][HEAD_DIM]
  bf16_t *residual_partials;      // [DOWN_COL_SPLITS][HIDDEN_DIM]
  int *residual_counts;           // [num_layers][HIDDEN_BLOCKS]
  bf16_t *silu_out;
  bf16_t *logits;

  int num_layers;
  int max_seq_len;
  int max_attn_partials;
  int pos_id;
  float attn_scale;
  float rms_norm_eps;
  int skip_attn_reduction;
};

struct alignas(16) Smem {
  float act[HIDDEN_DIM];
  float attn[ATTN_SCRATCH];
  float red[NUM_WARPS * MATVEC_BLOCK_SIZE / 2];
  float out[2 * MATVEC_BLOCK_SIZE];
  int instruction[INSTRUCTION_WIDTH];
  int last[HIDDEN_BLOCKS];        // output blocks completed by this instruction
  int timings[TIMING_WIDTH];
  long long start_clock;
};

__device__ __forceinline__ float bf16_to_float(bf16_t h) {
  return __uint_as_float((unsigned int)h << 16);
}

__device__ __forceinline__ bf16_t float_to_bf16(float f) {
  unsigned int u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4 &v, float *f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, LANES);
  return v;
}

// reductions over the 16 lanes of each half warp
__device__ __forceinline__ float half_warp_sum(float v) {
  #pragma unroll
  for (int o = LANES / 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, LANES);
  return v;
}

__device__ __forceinline__ float half_warp_max(float v) {
  #pragma unroll
  for (int o = LANES / 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o, LANES));
  return v;
}

__device__ __forceinline__ int *barrier(const Globals &g, int layer, int op, int idx) {
  return g.bar + ((size_t)layer * BAR_OPS + op) * BAR_WIDTH + idx;
}

__device__ __forceinline__ size_t kv_index(const Globals &g, int layer, int pos, int kv_head, int dim) {
  return (((size_t)layer * g.max_seq_len + pos) * NUM_KV_HEADS + kv_head) * HEAD_DIM + dim;
}

__device__ __forceinline__ void wait_counter(const int *p, int expected) {
  while (*(volatile const int *)p < expected) { }
}

__device__ __forceinline__ void record(Smem &sm, int event) {
#ifdef TIMING_RECORD
  sm.timings[event] = (int)(clock64() - sm.start_clock);
#endif
}

// Every thread of the block must call this function: the barriers inside
// would never be reached by the other threads if it were guarded by a
// single-thread condition.
__device__ void store_timings_and_reset(const Globals &g, Smem &sm, int instruction_index) {
  __syncthreads();
  int *dst = g.timings + ((size_t)blockIdx.x * g.num_instructions + instruction_index) * TIMING_WIDTH;
  for (int i = threadIdx.x; i < TIMING_WIDTH; i += NUM_THREADS) {
    dst[i] = sm.timings[i];
    sm.timings[i] = 0;
  }
  __syncthreads();
}

// residual connection: h + bf16(value)
__device__ __forceinline__ bf16_t residual_add(bf16_t h, bf16_t value) {
  return float_to_bf16(bf16_to_float(h) + bf16_to_float(value));
}

__device__ float block_sum(float v, Smem &sm) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
  v = warp_sum(v);
  if (lane == 0) sm.red[warp] = v;
  __syncthreads();
  float s = 0;
  #pragma unroll
  for (int w = 0; w < NUM_WARPS; w++) s += sm.red[w];
  __syncthreads();
  return s;
}

// act = x * rsqrt(mean(x^2) + eps) * w
__device__ void rms_norm(const bf16_t *x, const bf16_t *w, float eps, Smem &sm) {
  constexpr int N = HIDDEN_DIM / NUM_THREADS;
  float v[N];
  float ss = 0;
  #pragma unroll
  for (int k = 0; k < N; k++) {
    v[k] = bf16_to_float(x[threadIdx.x + k * NUM_THREADS]);
    ss += v[k] * v[k];
  }
  ss = block_sum(ss, sm);
  const float scale = rsqrtf(ss / HIDDEN_DIM + eps);
  #pragma unroll
  for (int k = 0; k < N; k++) {
    const int i = threadIdx.x + k * NUM_THREADS;
    sm.act[i] = v[k] * scale * bf16_to_float(w[i]);
  }
  __syncthreads();
}

__device__ void load_activations(const bf16_t *x, Smem &sm) {
  for (int i = threadIdx.x; i < HIDDEN_DIM; i += NUM_THREADS)
    sm.act[i] = bf16_to_float(x[i]);
  __syncthreads();
}

// A block of MATVEC_BLOCK_SIZE weight rows by HIDDEN_DIM columns is held in
// registers: each thread loads COLS_PER_THREAD columns of ROWS_PER_THREAD rows
constexpr int COLS_PER_THREAD = 8;
constexpr int THREADS_PER_ROW = HIDDEN_DIM / COLS_PER_THREAD;
constexpr int ROW_GROUPS = NUM_THREADS / THREADS_PER_ROW;
constexpr int ROWS_PER_THREAD = MATVEC_BLOCK_SIZE / ROW_GROUPS;
constexpr int WARPS_PER_GROUP = NUM_WARPS / ROW_GROUPS;

struct Tile {
  uint4 w[ROWS_PER_THREAD];
};

// The loads only depend on the weights, so the first block of an instruction
// is loaded before waiting on the dependencies of the instruction.
__device__ __forceinline__ void load_tile(Tile &t, const bf16_t *W, size_t ld) {
  const int col = (threadIdx.x % THREADS_PER_ROW) * COLS_PER_THREAD;
  const int row = (threadIdx.x / THREADS_PER_ROW) * ROWS_PER_THREAD;
  #pragma unroll
  for (int r = 0; r < ROWS_PER_THREAD; r++)
    t.w[r] = *reinterpret_cast<const uint4 *>(W + (size_t)(row + r) * ld + col);
}

// out[r] = sum_k W[r * ld + k] * act[k] for one block of MATVEC_BLOCK_SIZE rows
__device__ void matvec(const Tile &t, Smem &sm, float *out) {
  const int tid = threadIdx.x, lane = tid % LANES, warp = tid / LANES;
  const int col = (tid % THREADS_PER_ROW) * COLS_PER_THREAD;
  const uint4 *w = t.w;

  const float4 a0 = *reinterpret_cast<const float4 *>(sm.act + col);
  const float4 a1 = *reinterpret_cast<const float4 *>(sm.act + col + 4);
  const float a[COLS_PER_THREAD] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};

  float s[ROWS_PER_THREAD];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_THREAD; r++) {
    float f[COLS_PER_THREAD];
    unpack_bf16x8(w[r], f);
    s[r] = 0;
    #pragma unroll
    for (int e = 0; e < COLS_PER_THREAD; e++) s[r] += f[e] * a[e];
    s[r] = warp_sum(s[r]);
  }
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) sm.red[warp * ROWS_PER_THREAD + r] = s[r];
  }
  __syncthreads();
  if (tid < MATVEC_BLOCK_SIZE) {
    const int group = tid / ROWS_PER_THREAD, r = tid % ROWS_PER_THREAD;
    float t = 0;
    #pragma unroll
    for (int k = 0; k < WARPS_PER_GROUP; k++)
      t += sm.red[(group * WARPS_PER_GROUP + k) * ROWS_PER_THREAD + r];
    out[tid] = t;
  }
  __syncthreads();
}

// rms norm + qkv matvec + rope on q and k + append k and v to the kv cache
__device__ void rms_qkv_rope_append(const Globals &g, Smem &sm) {
  const int layer = sm.instruction[1];
  const int start_block = sm.instruction[2];
  const int end_block = sm.instruction[3];
  const bf16_t *W = g.qkv_weights + (size_t)layer * QKV_DIM * HIDDEN_DIM;

  Tile tile;
  load_tile(tile, W + (size_t)start_block * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);

  if (threadIdx.x == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    if (layer > 0)
      wait_counter(barrier(g, layer - 1, OPCODE_DownProjResidual - 1, 0),
                   HIDDEN_BLOCKS);
    __threadfence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  __syncthreads();

  rms_norm(g.hidden_states, g.attn_norm_weights + (size_t)layer * HIDDEN_DIM, g.rms_norm_eps, sm);

  for (int b = start_block; b < end_block; b++) {
    if (b > start_block)
      load_tile(tile, W + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);
    matvec(tile, sm, sm.out);
    const int i = threadIdx.x;
    if (i < MATVEC_BLOCK_SIZE) {
      float val = sm.out[i];
      if (b < V_BLK_START) {
        const int d = (b % (HEAD_DIM / MATVEC_BLOCK_SIZE)) * MATVEC_BLOCK_SIZE + i;
        const float c = g.rope_cos[g.pos_id * HEAD_DIM + d];
        const float s = g.rope_sin[g.pos_id * HEAD_DIM + d];
        const float pair = sm.out[i ^ 1];
        val = (i & 1) ? val * c + pair * s : val * c - pair * s;
      }
      const bf16_t o = float_to_bf16(val);
      if (b < K_BLK_START) {
        g.q_post_rope[b * MATVEC_BLOCK_SIZE + i] = o;
      } else if (b < V_BLK_START) {
        const int base = (b - K_BLK_START) * MATVEC_BLOCK_SIZE + i;
        g.k_cache[kv_index(g, layer, g.pos_id, base / HEAD_DIM, base % HEAD_DIM)] = o;
      } else {
        const int base = (b - V_BLK_START) * MATVEC_BLOCK_SIZE + i;
        g.v_cache[kv_index(g, layer, g.pos_id, base / HEAD_DIM, base % HEAD_DIM)] = o;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      record(sm, TEVENT_AT_GMEM_STORE);
      __threadfence();
      atomicAdd(barrier(g, layer, OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                        b / (HEAD_DIM / MATVEC_BLOCK_SIZE)), 1);
      record(sm, TEVENT_DONE_GMEM_STORE);
    }
  }
}

// attention of the GQA_RATIO query heads sharing one kv head over one
// partition of the sequence (online base-2 softmax, as in flash decoding)
__device__ void attention_partial(const Globals &g, Smem &sm) {
  const int layer = sm.instruction[1];
  const int kv_head = sm.instruction[2];
  const int num_partials = sm.instruction[3];
  const int partial_idx = sm.instruction[4];
  const int tid = threadIdx.x, lane = tid % LANES, warp = tid / LANES;
  const int q_head_start = kv_head * GQA_RATIO;

  const int seq_len = g.pos_id + 1;
  const int total_blocks = (seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
  const int blocks_per_partial = (total_blocks + num_partials - 1) / num_partials;
  const int start_blk = partial_idx * blocks_per_partial;
  const int end_blk = min(start_blk + blocks_per_partial, total_blocks);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    for (int h = 0; h < GQA_RATIO; h++)
      wait_counter(barrier(g, layer, OPCODE_RMS_QKV_MatVecRopeAppend - 1, q_head_start + h),
                   HEAD_DIM / MATVEC_BLOCK_SIZE);
    // the partition of the last block reads the key and value appended at pos_id;
    // it is not the last partition when the blocks do not fill all the partitions
    if (start_blk < end_blk && end_blk == total_blocks) {
      wait_counter(barrier(g, layer, OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                           NUM_ATTENTION_HEADS + kv_head), HEAD_DIM / MATVEC_BLOCK_SIZE);
      wait_counter(barrier(g, layer, OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                           NUM_ATTENTION_HEADS + NUM_KV_HEADS + kv_head), HEAD_DIM / MATVEC_BLOCK_SIZE);
    }
    __threadfence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  __syncthreads();

  float *q_s = sm.attn;                                  // [GQA_RATIO][HEAD_DIM]
  float *o_s = q_s + GQA_RATIO * HEAD_DIM;               // [NUM_WARPS][GQA_RATIO][HEAD_DIM]
  float *m_s = o_s + NUM_WARPS * GQA_RATIO * HEAD_DIM;   // [NUM_WARPS][GQA_RATIO]
  float *l_s = m_s + NUM_WARPS * GQA_RATIO;              // [NUM_WARPS][GQA_RATIO]

  if (tid < GQA_RATIO * HEAD_DIM)
    q_s[tid] = bf16_to_float(g.q_post_rope[q_head_start * HEAD_DIM + tid]);
  __syncthreads();

  const float softmax_temp = g.attn_scale * 1.44269504089f; // 1 / (sqrt(D_h) * ln(2))
  float max_vec[GQA_RATIO], last_scaled_max[GQA_RATIO], norm_vec[GQA_RATIO], o[GQA_RATIO][2];
  #pragma unroll
  for (int h = 0; h < GQA_RATIO; h++) {
    max_vec[h] = -INFINITY;
    last_scaled_max[h] = -INFINITY;
    norm_vec[h] = 0.f;
    o[h][0] = o[h][1] = 0.f;
  }

  // lane j and lane j + 16 compute half of the dot products of token j
  const int j = lane % KV_BLOCK_SIZE, half = lane / KV_BLOCK_SIZE;
  const size_t tok_stride = NUM_KV_HEADS * HEAD_DIM;
  const bf16_t *k_base = g.k_cache + kv_index(g, layer, 0, kv_head, 0);
  const bf16_t *v_base = g.v_cache + kv_index(g, layer, 0, kv_head, 0);

  for (int blk = start_blk + warp; blk < end_blk; blk += NUM_WARPS) {
    const int t0 = blk * KV_BLOCK_SIZE;
    const int t = t0 + j;

    // keys of token j (half of the head dimensions) and values of all the
    // tokens of the block (two head dimensions); invalid positions are zeros
    uint4 k_reg[HEAD_DIM / 16];
    unsigned int v_reg[KV_BLOCK_SIZE];
    const uint4 *kp = reinterpret_cast<const uint4 *>(k_base + t * tok_stride + half * (HEAD_DIM / 2));
    #pragma unroll
    for (int c = 0; c < HEAD_DIM / 16; c++)
      k_reg[c] = t < seq_len ? kp[c] : make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (int jj = 0; jj < KV_BLOCK_SIZE; jj++)
      v_reg[jj] = t0 + jj < seq_len
                ? *reinterpret_cast<const unsigned int *>(v_base + (t0 + jj) * tok_stride + 2 * lane)
                : 0u;

    float s[GQA_RATIO] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int c = 0; c < HEAD_DIM / 16; c++) {
      float kf[8];
      unpack_bf16x8(k_reg[c], kf);
      #pragma unroll
      for (int e = 0; e < 8; e++) {
        const int d = half * (HEAD_DIM / 2) + c * 8 + e;
        #pragma unroll
        for (int h = 0; h < GQA_RATIO; h++) s[h] += q_s[h * HEAD_DIM + d] * kf[e];
      }
    }
    float p[GQA_RATIO];
    #pragma unroll
    for (int h = 0; h < GQA_RATIO; h++) {
      s[h] += __shfl_xor_sync(0xffffffff, s[h], LANES / 2, LANES);
      if (t >= seq_len) s[h] = -999999999999.f;   // mask out invalid positions
      max_vec[h] = fmaxf(max_vec[h], half_warp_max(s[h]));
      const float scaled_max = max_vec[h] * softmax_temp;
      p[h] = exp2f(s[h] * softmax_temp - scaled_max);
      const float alpha = exp2f(last_scaled_max[h] - scaled_max);
      o[h][0] *= alpha;
      o[h][1] *= alpha;
      norm_vec[h] = norm_vec[h] * alpha + half_warp_sum(p[h]);
      last_scaled_max[h] = scaled_max;
    }
    // O += bf16(P) @ V, each lane accumulates two head dimensions
    #pragma unroll
    for (int h = 0; h < GQA_RATIO; h++) p[h] = bf16_to_float(float_to_bf16(p[h]));
    #pragma unroll
    for (int jj = 0; jj < KV_BLOCK_SIZE; jj++) {
      const float v0 = __uint_as_float(v_reg[jj] << 16);
      const float v1 = __uint_as_float(v_reg[jj] & 0xffff0000u);
      #pragma unroll
      for (int h = 0; h < GQA_RATIO; h++) {
        const float pb = __shfl_sync(0xffffffff, p[h], jj, LANES);
        o[h][0] += pb * v0;
        o[h][1] += pb * v1;
      }
    }
  }

  // combine the per-warp partial results
  const bool active = start_blk + warp < end_blk;
  #pragma unroll
  for (int h = 0; h < GQA_RATIO; h++) {
    o_s[(warp * GQA_RATIO + h) * HEAD_DIM + 2 * lane] = o[h][0];
    o_s[(warp * GQA_RATIO + h) * HEAD_DIM + 2 * lane + 1] = o[h][1];
    if (lane == 0) {
      m_s[warp * GQA_RATIO + h] = active ? last_scaled_max[h] : -INFINITY;
      l_s[warp * GQA_RATIO + h] = active ? norm_vec[h] : 0.f;
    }
  }
  __syncthreads();

  if (tid < GQA_RATIO * HEAD_DIM) {
    const int h = tid / HEAD_DIM, d = tid % HEAD_DIM;
    float M = -INFINITY;
    for (int w = 0; w < NUM_WARPS; w++) M = fmaxf(M, m_s[w * GQA_RATIO + h]);
    float L = 0.f, O = 0.f;
    for (int w = 0; w < NUM_WARPS; w++) {
      const float m = m_s[w * GQA_RATIO + h];
      if (m != -INFINITY) {
        const float f = exp2f(m - M);
        L += l_s[w * GQA_RATIO + h] * f;
        O += o_s[(w * GQA_RATIO + h) * HEAD_DIM + d] * f;
      }
    }
    float lse;
    if (start_blk < end_blk) {
      O /= L;
      lse = log2f(L) + M;
    } else {
      // no blocks processed: make the math work out during the reduction
      O = 0.f;
      lse = -INFINITY;
    }
    const int head = q_head_start + h;
    if (g.skip_attn_reduction) {
      g.attn_out[head * HEAD_DIM + d] = float_to_bf16(O);
    } else {
      g.attn_out_intermediates[((size_t)head * g.max_attn_partials + partial_idx) * HEAD_DIM + d] = O;
      if (d == 0) g.attn_lse_intermediates[(size_t)head * g.max_attn_partials + partial_idx] = lse;
    }
  }
  __syncthreads();

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_STORE);
    __threadfence();
    if (g.skip_attn_reduction) {
      atomicAdd(barrier(g, layer, OPCODE_AttentionReduction - 1, 0), GQA_RATIO);
    } else {
      for (int h = 0; h < GQA_RATIO; h++)
        atomicAdd(barrier(g, layer, OPCODE_PartialAttention - 1, q_head_start + h), 1);
    }
    record(sm, TEVENT_DONE_GMEM_STORE);
  }
}

// merge the attention partials of GQA_RATIO query heads
__device__ void attention_reduction(const Globals &g, Smem &sm) {
  const int layer = sm.instruction[1];
  const int q_head_start = sm.instruction[2];
  const int num_partials = sm.instruction[3];
  const int *reduction_list = sm.instruction + 6;
  const int tid = threadIdx.x, lane = tid % LANES, warp = tid / LANES;
  const int stride = g.max_attn_partials;

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    for (int h = 0; h < GQA_RATIO; h++)
      wait_counter(barrier(g, layer, OPCODE_PartialAttention - 1, q_head_start + h), num_partials);
    __threadfence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  __syncthreads();

  // the whole (padded) LSE rows of the query heads
  float *l_s = sm.attn;
  for (int i = tid; i < GQA_RATIO * stride; i += NUM_THREADS)
    l_s[i] = g.attn_lse_intermediates[(size_t)q_head_start * stride + i];
  __syncthreads();

  if (warp < GQA_RATIO) {
    const int head = q_head_start + warp;
    float acc[2] = {0.f, 0.f};
    float acc_lse = -INFINITY;
    for (int i = 0; i < num_partials; i++) {
      const int p = reduction_list[i];
      const float cur_lse = l_s[warp * stride + p];
      const float *src = g.attn_out_intermediates + ((size_t)head * stride + p) * HEAD_DIM + 2 * lane;
      const float max_lse = fmaxf(acc_lse, cur_lse);
      const float acc_exp = exp2f(acc_lse - max_lse);
      const float cur_exp = exp2f(cur_lse - max_lse);
      const float new_denom = acc_exp + cur_exp;
      const float acc_scale = acc_exp / new_denom;
      const float cur_scale = cur_exp / new_denom;
      acc[0] = acc[0] * acc_scale + src[0] * cur_scale;
      acc[1] = acc[1] * acc_scale + src[1] * cur_scale;
      acc_lse = max_lse + log2f(new_denom);
    }
    g.attn_out[head * HEAD_DIM + 2 * lane] = float_to_bf16(acc[0]);
    g.attn_out[head * HEAD_DIM + 2 * lane + 1] = float_to_bf16(acc[1]);
  }
  __syncthreads();

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_STORE);
    __threadfence();
    atomicAdd(barrier(g, layer, OPCODE_AttentionReduction - 1, 0), GQA_RATIO);
    record(sm, TEVENT_DONE_GMEM_STORE);
  }
}

// hidden_states += W @ input, where an instruction computes the reduction
// column reduction_block of the output blocks [start_block, end_block).
//
// The o projection has a single reduction column, so its instruction updates
// the hidden states directly. The down projection has DOWN_COL_SPLITS columns
// computed by different instructions: each stores its partial results rounded
// to bf16, as in the residual add, and the last instruction to finish an
// output block adds the partials to the hidden states in column order. The
// result therefore does not depend on the order in which the instructions
// finish. The hidden states are only modified once all the columns of a block
// are done, that is after every up/gate instruction, which reads them in its
// rms norm, has finished.
__device__ void matvec_residual(const Globals &g, Smem &sm, const bf16_t *weights, int in_dim,
                                const bf16_t *input, int prev_opcode, int expected_count,
                                int opcode) {
  const int layer = sm.instruction[1];
  const int start_block = sm.instruction[2];
  const int end_block = sm.instruction[3];
  const int reduction_block = sm.instruction[4];
  const int num_splits = in_dim / HIDDEN_DIM;
  const int start_col = reduction_block * HIDDEN_DIM;
  const bf16_t *W = weights + (size_t)layer * HIDDEN_DIM * in_dim + start_col;

  Tile tile;
  load_tile(tile, W + (size_t)start_block * MATVEC_BLOCK_SIZE * in_dim, in_dim);

  if (threadIdx.x == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    wait_counter(barrier(g, layer, prev_opcode - 1, reduction_block), expected_count);
    __threadfence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  __syncthreads();

  load_activations(input + start_col, sm);

  for (int b = start_block; b < end_block; b++) {
    if (b > start_block)
      load_tile(tile, W + (size_t)b * MATVEC_BLOCK_SIZE * in_dim, in_dim);
    matvec(tile, sm, sm.out);
    if (threadIdx.x < MATVEC_BLOCK_SIZE) {
      const int i = b * MATVEC_BLOCK_SIZE + threadIdx.x;
      if (num_splits == 1)
        g.hidden_states[i] = residual_add(g.hidden_states[i], float_to_bf16(sm.out[threadIdx.x]));
      else
        g.residual_partials[(size_t)reduction_block * HIDDEN_DIM + i] = float_to_bf16(sm.out[threadIdx.x]);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) record(sm, TEVENT_AT_GMEM_STORE);
  if (num_splits == 1) {
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(barrier(g, layer, opcode - 1, 0), end_block - start_block);
    }
  } else {
    // A thread per output block counts the instructions that are done with
    // it; the thread that sees the last one acquires the partial results.
    const int num_blocks = end_block - start_block;
    static_assert(HIDDEN_BLOCKS <= NUM_THREADS, "one thread per output block");
    if (threadIdx.x < num_blocks) {
      __threadfence();
      const int is_last = atomicAdd(g.residual_counts + layer * HIDDEN_BLOCKS + start_block + threadIdx.x, 1)
                          == num_splits - 1;
      if (is_last) __threadfence();
      sm.last[threadIdx.x] = is_last;
    }
    __syncthreads();
    // add the partial results of the completed blocks, in column order
    for (int e = threadIdx.x; e < num_blocks * MATVEC_BLOCK_SIZE; e += NUM_THREADS) {
      if (sm.last[e / MATVEC_BLOCK_SIZE]) {
        const int i = start_block * MATVEC_BLOCK_SIZE + e;
        bf16_t h = g.hidden_states[i];
        for (int c = 0; c < num_splits; c++)
          h = residual_add(h, g.residual_partials[(size_t)c * HIDDEN_DIM + i]);
        g.hidden_states[i] = h;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int completed = 0;
      for (int k = 0; k < num_blocks; k++) completed += sm.last[k];
      if (completed > 0) {
        __threadfence();
        atomicAdd(barrier(g, layer, opcode - 1, 0), completed);
      }
    }
  }
  if (threadIdx.x == 0) record(sm, TEVENT_DONE_GMEM_STORE);
}

// rms norm + up and gate matvecs + silu
__device__ void rms_upgate_silu(const Globals &g, Smem &sm) {
  const int layer = sm.instruction[1];
  const int num_blocks = sm.instruction[2];
  const int *block_idxs = sm.instruction + 3;
  const bf16_t *up = g.up_weights + (size_t)layer * INTERMEDIATE_DIM * HIDDEN_DIM;
  const bf16_t *gate = g.gate_weights + (size_t)layer * INTERMEDIATE_DIM * HIDDEN_DIM;

  Tile tile;
  load_tile(tile, up + (size_t)block_idxs[0] * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);

  if (threadIdx.x == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    wait_counter(barrier(g, layer, OPCODE_O_ProjResidual - 1, 0), HIDDEN_BLOCKS);
    __threadfence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  __syncthreads();

  rms_norm(g.hidden_states, g.mlp_norm_weights + (size_t)layer * HIDDEN_DIM, g.rms_norm_eps, sm);

  for (int k = 0; k < num_blocks; k++) {
    const int b = block_idxs[k];
    if (k > 0)
      load_tile(tile, up + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);
    matvec(tile, sm, sm.out);
    load_tile(tile, gate + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);
    matvec(tile, sm, sm.out + MATVEC_BLOCK_SIZE);
    const int i = threadIdx.x;
    if (i < MATVEC_BLOCK_SIZE) {
      const float up = sm.out[i];
      const float gate = sm.out[MATVEC_BLOCK_SIZE + i];
      g.silu_out[b * MATVEC_BLOCK_SIZE + i] = float_to_bf16(up * (gate / (1.f + expf(-gate))));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      record(sm, TEVENT_AT_GMEM_STORE);
      __threadfence();
      atomicAdd(barrier(g, layer, OPCODE_RMS_DoubleMatVecSiLU - 1,
                        b * MATVEC_BLOCK_SIZE / HIDDEN_DIM), 1);
      record(sm, TEVENT_DONE_GMEM_STORE);
    }
  }
}

// rms norm + lm head
__device__ void rms_lm_head(const Globals &g, Smem &sm) {
  const int start_block = sm.instruction[1];
  const int end_block = sm.instruction[2];
  const bf16_t *W = g.lm_head_weights;

  Tile tile;
  load_tile(tile, W + (size_t)start_block * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);

  if (threadIdx.x == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    wait_counter(barrier(g, g.num_layers - 1, OPCODE_DownProjResidual - 1, 0),
                 HIDDEN_BLOCKS);
    __threadfence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  __syncthreads();

  rms_norm(g.hidden_states, g.lm_head_norm_weights, g.rms_norm_eps, sm);

  for (int b = start_block; b < end_block; b++) {
    if (b > start_block)
      load_tile(tile, W + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM);
    matvec(tile, sm, sm.out);
    if (threadIdx.x < MATVEC_BLOCK_SIZE)
      g.logits[b * MATVEC_BLOCK_SIZE + threadIdx.x] = float_to_bf16(sm.out[threadIdx.x]);
  }
}

__device__ void dispatch(const Globals &g, Smem &sm) {
  switch (sm.instruction[0]) {
    case OPCODE_RMS_QKV_MatVecRopeAppend:
      rms_qkv_rope_append(g, sm);
      break;
    case OPCODE_PartialAttention:
      attention_partial(g, sm);
      break;
    case OPCODE_AttentionReduction:
      attention_reduction(g, sm);
      break;
    case OPCODE_O_ProjResidual:
      matvec_residual(g, sm, g.o_weights, HIDDEN_DIM, g.attn_out,
                      OPCODE_AttentionReduction, NUM_ATTENTION_HEADS, OPCODE_O_ProjResidual);
      break;
    case OPCODE_RMS_DoubleMatVecSiLU:
      rms_upgate_silu(g, sm);
      break;
    case OPCODE_DownProjResidual:
      matvec_residual(g, sm, g.down_weights, INTERMEDIATE_DIM, g.silu_out,
                      OPCODE_RMS_DoubleMatVecSiLU, HIDDEN_BLOCKS, OPCODE_DownProjResidual);
      break;
    case OPCODE_RMS_LM_Head:
      rms_lm_head(g, sm);
      break;
    default:  // no-op
      break;
  }
}

// Persistent kernel: each block interprets its own instruction queue. The
// queue index is the dense block index, since physical SM ids may be sparse.
__global__ void __launch_bounds__(NUM_THREADS, 1)
megakernel(const Globals g)
{
  __shared__ Smem sm;
  const int worker = blockIdx.x;

  if (threadIdx.x == 0) sm.start_clock = clock64();
  for (int i = threadIdx.x; i < TIMING_WIDTH; i += NUM_THREADS) sm.timings[i] = 0;
  __syncthreads();

  for (int n = 0; n < g.num_instructions; n++) {
    const int *instruction = g.instructions + ((size_t)worker * g.num_instructions + n) * INSTRUCTION_WIDTH;
    if (threadIdx.x < INSTRUCTION_WIDTH) sm.instruction[threadIdx.x] = instruction[threadIdx.x];
    __syncthreads();

    if (threadIdx.x == 0) record(sm, TEVENT_CONTROLLER_START);
    dispatch(g, sm);

#ifdef TIMING_RECORD
    if (threadIdx.x == 0) record(sm, TEVENT_CONTROLLER_END);
    store_timings_and_reset(g, sm, n);
#endif
    __syncthreads();
  }
}

// One instruction per block (kernel per operation)
__global__ void __launch_bounds__(NUM_THREADS, 1)
op_kernel(const Globals g, const int *instructions)
{
  __shared__ Smem sm;
  if (threadIdx.x < INSTRUCTION_WIDTH)
    sm.instruction[threadIdx.x] = instructions[blockIdx.x * INSTRUCTION_WIDTH + threadIdx.x];
  __syncthreads();
  dispatch(g, sm);
}

#endif
