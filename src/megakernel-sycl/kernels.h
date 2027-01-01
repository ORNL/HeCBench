#ifndef MEGAKERNEL_KERNELS_H
#define MEGAKERNEL_KERNELS_H

#include <sycl/sycl.hpp>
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

template <typename T>
using device_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed,
                                       sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;

inline float bf16_to_float(bf16_t h) {
  return sycl::bit_cast<float>((unsigned int)h << 16);
}

inline bf16_t float_to_bf16(float f) {
  unsigned int u = sycl::bit_cast<unsigned int>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}

inline void unpack_bf16x8(const sycl::uint4 &v, float *f) {
  f[0] = sycl::bit_cast<float>(v.x() << 16); f[1] = sycl::bit_cast<float>(v.x() & 0xffff0000u);
  f[2] = sycl::bit_cast<float>(v.y() << 16); f[3] = sycl::bit_cast<float>(v.y() & 0xffff0000u);
  f[4] = sycl::bit_cast<float>(v.z() << 16); f[5] = sycl::bit_cast<float>(v.z() & 0xffff0000u);
  f[6] = sycl::bit_cast<float>(v.w() << 16); f[7] = sycl::bit_cast<float>(v.w() & 0xffff0000u);
}

// barrier of the work-group (__syncthreads)
inline void block_barrier(const sycl::nd_item<1> &item) {
  sycl::group_barrier(item.get_group());
}

inline float warp_sum(float v, const sycl::nd_item<1> &item) {
  auto sg = item.get_sub_group();
  #pragma unroll
  for (int o = LANES / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
  return v;
}

// reductions over the 16 lanes of each half warp
inline float half_warp_sum(float v, const sycl::nd_item<1> &item) {
  auto sg = item.get_sub_group();
  #pragma unroll
  for (int o = LANES / 4; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
  return v;
}

inline float half_warp_max(float v, const sycl::nd_item<1> &item) {
  auto sg = item.get_sub_group();
  #pragma unroll
  for (int o = LANES / 4; o > 0; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
  return v;
}

inline int *barrier(const Globals &g, int layer, int op, int idx) {
  return g.bar + ((size_t)layer * BAR_OPS + op) * BAR_WIDTH + idx;
}

inline size_t kv_index(const Globals &g, int layer, int pos, int kv_head, int dim) {
  return (((size_t)layer * g.max_seq_len + pos) * NUM_KV_HEADS + kv_head) * HEAD_DIM + dim;
}

inline void wait_counter(int *p, int expected) {
  device_atomic<int> counter(*p);
  while (counter.load() < expected) {}
}

inline void device_fence() {
  sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
}

inline long long device_clock() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  return __nvvm_read_ptx_sreg_clock64();
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
  return __builtin_readcyclecounter();
#elif defined(SYCL_EXT_ONEAPI_CLOCK)
  return sycl::ext::oneapi::experimental::clock<
      sycl::ext::oneapi::experimental::clock_scope::device>();
#else
  return 0;
#endif
}

inline void record(Smem &sm, int event) {
#ifdef TIMING_RECORD
  sm.timings[event] = (int)(device_clock() - sm.start_clock);
#endif
}

// Every work-item of the group must call this function: the barriers inside
// would never be reached by the other work-items if it were guarded by a
// single work-item condition.
void store_timings_and_reset(const Globals &g, Smem &sm, int instruction_index,
                             const sycl::nd_item<1> &item) {
  block_barrier(item);
  int *dst = g.timings + ((size_t)item.get_group(0) * g.num_instructions + instruction_index) * TIMING_WIDTH;
  for (int i = item.get_local_id(0); i < TIMING_WIDTH; i += NUM_THREADS) {
    dst[i] = sm.timings[i];
    sm.timings[i] = 0;
  }
  block_barrier(item);
}

// residual connection: h + bf16(value)
inline bf16_t residual_add(bf16_t h, bf16_t value) {
  return float_to_bf16(bf16_to_float(h) + bf16_to_float(value));
}

float block_sum(float v, Smem &sm, const sycl::nd_item<1> &item) {
  const int lane = item.get_local_id(0) % LANES, warp = item.get_local_id(0) / LANES;
  v = warp_sum(v, item);
  if (lane == 0) sm.red[warp] = v;
  block_barrier(item);
  float s = 0;
  #pragma unroll
  for (int w = 0; w < NUM_WARPS; w++) s += sm.red[w];
  block_barrier(item);
  return s;
}

// act = x * rsqrt(mean(x^2) + eps) * w
void rms_norm(const bf16_t *x, const bf16_t *w, float eps, Smem &sm,
              const sycl::nd_item<1> &item) {
  constexpr int N = HIDDEN_DIM / NUM_THREADS;
  const int tid = item.get_local_id(0);
  float v[N];
  float ss = 0;
  #pragma unroll
  for (int k = 0; k < N; k++) {
    v[k] = bf16_to_float(x[tid + k * NUM_THREADS]);
    ss += v[k] * v[k];
  }
  ss = block_sum(ss, sm, item);
  const float scale = sycl::rsqrt(ss / HIDDEN_DIM + eps);
  #pragma unroll
  for (int k = 0; k < N; k++) {
    const int i = tid + k * NUM_THREADS;
    sm.act[i] = v[k] * scale * bf16_to_float(w[i]);
  }
  block_barrier(item);
}

void load_activations(const bf16_t *x, Smem &sm, const sycl::nd_item<1> &item) {
  for (int i = item.get_local_id(0); i < HIDDEN_DIM; i += NUM_THREADS)
    sm.act[i] = bf16_to_float(x[i]);
  block_barrier(item);
}

// A block of MATVEC_BLOCK_SIZE weight rows by HIDDEN_DIM columns is held in
// registers: each work-item loads COLS_PER_THREAD columns of ROWS_PER_THREAD rows
constexpr int COLS_PER_THREAD = 8;
constexpr int THREADS_PER_ROW = HIDDEN_DIM / COLS_PER_THREAD;
constexpr int ROW_GROUPS = NUM_THREADS / THREADS_PER_ROW;
constexpr int ROWS_PER_THREAD = MATVEC_BLOCK_SIZE / ROW_GROUPS;
constexpr int WARPS_PER_GROUP = NUM_WARPS / ROW_GROUPS;

struct Tile {
  sycl::uint4 w[ROWS_PER_THREAD];
};

// The loads only depend on the weights, so the first block of an instruction
// is loaded before waiting on the dependencies of the instruction.
inline void load_tile(Tile &t, const bf16_t *W, size_t ld, const sycl::nd_item<1> &item) {
  const int col = (item.get_local_id(0) % THREADS_PER_ROW) * COLS_PER_THREAD;
  const int row = (item.get_local_id(0) / THREADS_PER_ROW) * ROWS_PER_THREAD;
  #pragma unroll
  for (int r = 0; r < ROWS_PER_THREAD; r++)
    t.w[r] = *reinterpret_cast<const sycl::uint4 *>(W + (size_t)(row + r) * ld + col);
}

// out[r] = sum_k W[r * ld + k] * act[k] for one block of MATVEC_BLOCK_SIZE rows
void matvec(const Tile &t, Smem &sm, float *out, const sycl::nd_item<1> &item) {
  const int tid = item.get_local_id(0), lane = tid % LANES, warp = tid / LANES;
  const int col = (tid % THREADS_PER_ROW) * COLS_PER_THREAD;
  const sycl::uint4 *w = t.w;

  const sycl::float4 a0 = *reinterpret_cast<const sycl::float4 *>(sm.act + col);
  const sycl::float4 a1 = *reinterpret_cast<const sycl::float4 *>(sm.act + col + 4);
  const float a[COLS_PER_THREAD] = {a0.x(), a0.y(), a0.z(), a0.w(), a1.x(), a1.y(), a1.z(), a1.w()};

  float s[ROWS_PER_THREAD];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_THREAD; r++) {
    float f[COLS_PER_THREAD];
    unpack_bf16x8(w[r], f);
    s[r] = 0;
    #pragma unroll
    for (int e = 0; e < COLS_PER_THREAD; e++) s[r] += f[e] * a[e];
    s[r] = warp_sum(s[r], item);
  }
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) sm.red[warp * ROWS_PER_THREAD + r] = s[r];
  }
  block_barrier(item);
  if (tid < MATVEC_BLOCK_SIZE) {
    const int group = tid / ROWS_PER_THREAD, r = tid % ROWS_PER_THREAD;
    float t = 0;
    #pragma unroll
    for (int k = 0; k < WARPS_PER_GROUP; k++)
      t += sm.red[(group * WARPS_PER_GROUP + k) * ROWS_PER_THREAD + r];
    out[tid] = t;
  }
  block_barrier(item);
}

// rms norm + qkv matvec + rope on q and k + append k and v to the kv cache
void rms_qkv_rope_append(const Globals &g, Smem &sm, const sycl::nd_item<1> &item) {
  const int layer = sm.instruction[1];
  const int start_block = sm.instruction[2];
  const int end_block = sm.instruction[3];
  const int tid = item.get_local_id(0);
  const bf16_t *W = g.qkv_weights + (size_t)layer * QKV_DIM * HIDDEN_DIM;

  Tile tile;
  load_tile(tile, W + (size_t)start_block * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    if (layer > 0)
      wait_counter(barrier(g, layer - 1, OPCODE_DownProjResidual - 1, 0),
                   HIDDEN_BLOCKS);
    device_fence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  block_barrier(item);

  rms_norm(g.hidden_states, g.attn_norm_weights + (size_t)layer * HIDDEN_DIM, g.rms_norm_eps, sm, item);

  for (int b = start_block; b < end_block; b++) {
    if (b > start_block)
      load_tile(tile, W + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);
    matvec(tile, sm, sm.out, item);
    const int i = tid;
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
    block_barrier(item);
    if (tid == 0) {
      record(sm, TEVENT_AT_GMEM_STORE);
      device_fence();
      device_atomic<int>(*barrier(g, layer, OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                                  b / (HEAD_DIM / MATVEC_BLOCK_SIZE))).fetch_add(1);
      record(sm, TEVENT_DONE_GMEM_STORE);
    }
  }
}

// attention of the GQA_RATIO query heads sharing one kv head over one
// partition of the sequence (online base-2 softmax, as in flash decoding)
void attention_partial(const Globals &g, Smem &sm, const sycl::nd_item<1> &item) {
  const int layer = sm.instruction[1];
  const int kv_head = sm.instruction[2];
  const int num_partials = sm.instruction[3];
  const int partial_idx = sm.instruction[4];
  const int tid = item.get_local_id(0), lane = tid % LANES, warp = tid / LANES;
  const int q_head_start = kv_head * GQA_RATIO;
  auto sg = item.get_sub_group();
  // first lane of this warp in a sub-group that may be wider than LANES
  const int sg_base = sg.get_local_linear_id() / LANES * LANES;

  const int seq_len = g.pos_id + 1;
  const int total_blocks = (seq_len + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
  const int blocks_per_partial = (total_blocks + num_partials - 1) / num_partials;
  const int start_blk = partial_idx * blocks_per_partial;
  const int end_blk = sycl::min(start_blk + blocks_per_partial, total_blocks);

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
    device_fence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  block_barrier(item);

  float *q_s = sm.attn;                                  // [GQA_RATIO][HEAD_DIM]
  float *o_s = q_s + GQA_RATIO * HEAD_DIM;               // [NUM_WARPS][GQA_RATIO][HEAD_DIM]
  float *m_s = o_s + NUM_WARPS * GQA_RATIO * HEAD_DIM;   // [NUM_WARPS][GQA_RATIO]
  float *l_s = m_s + NUM_WARPS * GQA_RATIO;              // [NUM_WARPS][GQA_RATIO]

  if (tid < GQA_RATIO * HEAD_DIM)
    q_s[tid] = bf16_to_float(g.q_post_rope[q_head_start * HEAD_DIM + tid]);
  block_barrier(item);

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
    sycl::uint4 k_reg[HEAD_DIM / 16];
    unsigned int v_reg[KV_BLOCK_SIZE];
    const sycl::uint4 *kp = reinterpret_cast<const sycl::uint4 *>(k_base + t * tok_stride + half * (HEAD_DIM / 2));
    #pragma unroll
    for (int c = 0; c < HEAD_DIM / 16; c++)
      k_reg[c] = t < seq_len ? kp[c] : sycl::uint4(0, 0, 0, 0);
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
      s[h] += sycl::permute_group_by_xor(sg, s[h], LANES / 2);
      if (t >= seq_len) s[h] = -999999999999.f;   // mask out invalid positions
      max_vec[h] = sycl::fmax(max_vec[h], half_warp_max(s[h], item));
      const float scaled_max = max_vec[h] * softmax_temp;
      p[h] = sycl::exp2(s[h] * softmax_temp - scaled_max);
      const float alpha = sycl::exp2(last_scaled_max[h] - scaled_max);
      o[h][0] *= alpha;
      o[h][1] *= alpha;
      norm_vec[h] = norm_vec[h] * alpha + half_warp_sum(p[h], item);
      last_scaled_max[h] = scaled_max;
    }
    // O += bf16(P) @ V, each lane accumulates two head dimensions
    #pragma unroll
    for (int h = 0; h < GQA_RATIO; h++) p[h] = bf16_to_float(float_to_bf16(p[h]));
    #pragma unroll
    for (int jj = 0; jj < KV_BLOCK_SIZE; jj++) {
      const float v0 = sycl::bit_cast<float>(v_reg[jj] << 16);
      const float v1 = sycl::bit_cast<float>(v_reg[jj] & 0xffff0000u);
      #pragma unroll
      for (int h = 0; h < GQA_RATIO; h++) {
        const float pb = sycl::select_from_group(sg, p[h], sg_base + jj);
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
  block_barrier(item);

  if (tid < GQA_RATIO * HEAD_DIM) {
    const int h = tid / HEAD_DIM, d = tid % HEAD_DIM;
    float M = -INFINITY;
    for (int w = 0; w < NUM_WARPS; w++) M = sycl::fmax(M, m_s[w * GQA_RATIO + h]);
    float L = 0.f, O = 0.f;
    for (int w = 0; w < NUM_WARPS; w++) {
      const float m = m_s[w * GQA_RATIO + h];
      if (m != -INFINITY) {
        const float f = sycl::exp2(m - M);
        L += l_s[w * GQA_RATIO + h] * f;
        O += o_s[(w * GQA_RATIO + h) * HEAD_DIM + d] * f;
      }
    }
    float lse;
    if (start_blk < end_blk) {
      O /= L;
      lse = sycl::log2(L) + M;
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
  block_barrier(item);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_STORE);
    device_fence();
    if (g.skip_attn_reduction) {
      device_atomic<int>(*barrier(g, layer, OPCODE_AttentionReduction - 1, 0)).fetch_add(GQA_RATIO);
    } else {
      for (int h = 0; h < GQA_RATIO; h++)
        device_atomic<int>(*barrier(g, layer, OPCODE_PartialAttention - 1, q_head_start + h)).fetch_add(1);
    }
    record(sm, TEVENT_DONE_GMEM_STORE);
  }
}

// merge the attention partials of GQA_RATIO query heads
void attention_reduction(const Globals &g, Smem &sm, const sycl::nd_item<1> &item) {
  const int layer = sm.instruction[1];
  const int q_head_start = sm.instruction[2];
  const int num_partials = sm.instruction[3];
  const int *reduction_list = sm.instruction + 6;
  const int tid = item.get_local_id(0), lane = tid % LANES, warp = tid / LANES;
  const int stride = g.max_attn_partials;

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    for (int h = 0; h < GQA_RATIO; h++)
      wait_counter(barrier(g, layer, OPCODE_PartialAttention - 1, q_head_start + h), num_partials);
    device_fence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  block_barrier(item);

  // the whole (padded) LSE rows of the query heads
  float *l_s = sm.attn;
  for (int i = tid; i < GQA_RATIO * stride; i += NUM_THREADS)
    l_s[i] = g.attn_lse_intermediates[(size_t)q_head_start * stride + i];
  block_barrier(item);

  if (warp < GQA_RATIO) {
    const int head = q_head_start + warp;
    float acc[2] = {0.f, 0.f};
    float acc_lse = -INFINITY;
    for (int i = 0; i < num_partials; i++) {
      const int p = reduction_list[i];
      const float cur_lse = l_s[warp * stride + p];
      const float *src = g.attn_out_intermediates + ((size_t)head * stride + p) * HEAD_DIM + 2 * lane;
      const float max_lse = sycl::fmax(acc_lse, cur_lse);
      const float acc_exp = sycl::exp2(acc_lse - max_lse);
      const float cur_exp = sycl::exp2(cur_lse - max_lse);
      const float new_denom = acc_exp + cur_exp;
      const float acc_scale = acc_exp / new_denom;
      const float cur_scale = cur_exp / new_denom;
      acc[0] = acc[0] * acc_scale + src[0] * cur_scale;
      acc[1] = acc[1] * acc_scale + src[1] * cur_scale;
      acc_lse = max_lse + sycl::log2(new_denom);
    }
    g.attn_out[head * HEAD_DIM + 2 * lane] = float_to_bf16(acc[0]);
    g.attn_out[head * HEAD_DIM + 2 * lane + 1] = float_to_bf16(acc[1]);
  }
  block_barrier(item);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_STORE);
    device_fence();
    device_atomic<int>(*barrier(g, layer, OPCODE_AttentionReduction - 1, 0)).fetch_add(GQA_RATIO);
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
void matvec_residual(const Globals &g, Smem &sm, const bf16_t *weights, int in_dim,
                     const bf16_t *input, int prev_opcode, int expected_count, int opcode,
                     const sycl::nd_item<1> &item) {
  const int layer = sm.instruction[1];
  const int start_block = sm.instruction[2];
  const int end_block = sm.instruction[3];
  const int reduction_block = sm.instruction[4];
  const int num_splits = in_dim / HIDDEN_DIM;
  const int start_col = reduction_block * HIDDEN_DIM;
  const int tid = item.get_local_id(0);
  const bf16_t *W = weights + (size_t)layer * HIDDEN_DIM * in_dim + start_col;

  Tile tile;
  load_tile(tile, W + (size_t)start_block * MATVEC_BLOCK_SIZE * in_dim, in_dim, item);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    wait_counter(barrier(g, layer, prev_opcode - 1, reduction_block), expected_count);
    device_fence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  block_barrier(item);

  load_activations(input + start_col, sm, item);

  for (int b = start_block; b < end_block; b++) {
    if (b > start_block)
      load_tile(tile, W + (size_t)b * MATVEC_BLOCK_SIZE * in_dim, in_dim, item);
    matvec(tile, sm, sm.out, item);
    if (tid < MATVEC_BLOCK_SIZE) {
      const int i = b * MATVEC_BLOCK_SIZE + tid;
      if (num_splits == 1)
        g.hidden_states[i] = residual_add(g.hidden_states[i], float_to_bf16(sm.out[tid]));
      else
        g.residual_partials[(size_t)reduction_block * HIDDEN_DIM + i] = float_to_bf16(sm.out[tid]);
    }
  }
  block_barrier(item);

  if (tid == 0) record(sm, TEVENT_AT_GMEM_STORE);
  if (num_splits == 1) {
    if (tid == 0) {
      device_fence();
      device_atomic<int>(*barrier(g, layer, opcode - 1, 0)).fetch_add(end_block - start_block);
    }
  } else {
    // A work-item per output block counts the instructions that are done with
    // it; the work-item that sees the last one acquires the partial results.
    const int num_blocks = end_block - start_block;
    static_assert(HIDDEN_BLOCKS <= NUM_THREADS, "one work-item per output block");
    if (tid < num_blocks) {
      device_fence();
      const int is_last =
          device_atomic<int>(*(g.residual_counts + layer * HIDDEN_BLOCKS + start_block + tid)).fetch_add(1)
          == num_splits - 1;
      if (is_last) device_fence();
      sm.last[tid] = is_last;
    }
    block_barrier(item);
    // add the partial results of the completed blocks, in column order
    for (int e = tid; e < num_blocks * MATVEC_BLOCK_SIZE; e += NUM_THREADS) {
      if (sm.last[e / MATVEC_BLOCK_SIZE]) {
        const int i = start_block * MATVEC_BLOCK_SIZE + e;
        bf16_t h = g.hidden_states[i];
        for (int c = 0; c < num_splits; c++)
          h = residual_add(h, g.residual_partials[(size_t)c * HIDDEN_DIM + i]);
        g.hidden_states[i] = h;
      }
    }
    block_barrier(item);
    if (tid == 0) {
      int completed = 0;
      for (int k = 0; k < num_blocks; k++) completed += sm.last[k];
      if (completed > 0) {
        device_fence();
        device_atomic<int>(*barrier(g, layer, opcode - 1, 0)).fetch_add(completed);
      }
    }
  }
  if (tid == 0) record(sm, TEVENT_DONE_GMEM_STORE);
}

// rms norm + up and gate matvecs + silu
void rms_upgate_silu(const Globals &g, Smem &sm, const sycl::nd_item<1> &item) {
  const int layer = sm.instruction[1];
  const int num_blocks = sm.instruction[2];
  const int *block_idxs = sm.instruction + 3;
  const int tid = item.get_local_id(0);
  const bf16_t *up = g.up_weights + (size_t)layer * INTERMEDIATE_DIM * HIDDEN_DIM;
  const bf16_t *gate = g.gate_weights + (size_t)layer * INTERMEDIATE_DIM * HIDDEN_DIM;

  Tile tile;
  load_tile(tile, up + (size_t)block_idxs[0] * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    wait_counter(barrier(g, layer, OPCODE_O_ProjResidual - 1, 0), HIDDEN_BLOCKS);
    device_fence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  block_barrier(item);

  rms_norm(g.hidden_states, g.mlp_norm_weights + (size_t)layer * HIDDEN_DIM, g.rms_norm_eps, sm, item);

  for (int k = 0; k < num_blocks; k++) {
    const int b = block_idxs[k];
    if (k > 0)
      load_tile(tile, up + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);
    matvec(tile, sm, sm.out, item);
    load_tile(tile, gate + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);
    matvec(tile, sm, sm.out + MATVEC_BLOCK_SIZE, item);
    const int i = tid;
    if (i < MATVEC_BLOCK_SIZE) {
      const float up_out = sm.out[i];
      const float gate_out = sm.out[MATVEC_BLOCK_SIZE + i];
      g.silu_out[b * MATVEC_BLOCK_SIZE + i] =
          float_to_bf16(up_out * (gate_out / (1.f + sycl::exp(-gate_out))));
    }
    block_barrier(item);
    if (tid == 0) {
      record(sm, TEVENT_AT_GMEM_STORE);
      device_fence();
      device_atomic<int>(*barrier(g, layer, OPCODE_RMS_DoubleMatVecSiLU - 1,
                                  b * MATVEC_BLOCK_SIZE / HIDDEN_DIM)).fetch_add(1);
      record(sm, TEVENT_DONE_GMEM_STORE);
    }
  }
}

// rms norm + lm head
void rms_lm_head(const Globals &g, Smem &sm, const sycl::nd_item<1> &item) {
  const int start_block = sm.instruction[1];
  const int end_block = sm.instruction[2];
  const int tid = item.get_local_id(0);
  const bf16_t *W = g.lm_head_weights;

  Tile tile;
  load_tile(tile, W + (size_t)start_block * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);

  if (tid == 0) {
    record(sm, TEVENT_AT_GMEM_WAIT);
    wait_counter(barrier(g, g.num_layers - 1, OPCODE_DownProjResidual - 1, 0),
                 HIDDEN_BLOCKS);
    device_fence();
    record(sm, TEVENT_DONE_GMEM_WAIT);
  }
  block_barrier(item);

  rms_norm(g.hidden_states, g.lm_head_norm_weights, g.rms_norm_eps, sm, item);

  for (int b = start_block; b < end_block; b++) {
    if (b > start_block)
      load_tile(tile, W + (size_t)b * MATVEC_BLOCK_SIZE * HIDDEN_DIM, HIDDEN_DIM, item);
    matvec(tile, sm, sm.out, item);
    if (tid < MATVEC_BLOCK_SIZE)
      g.logits[b * MATVEC_BLOCK_SIZE + tid] = float_to_bf16(sm.out[tid]);
  }
}

void dispatch(const Globals &g, Smem &sm, const sycl::nd_item<1> &item) {
  switch (sm.instruction[0]) {
    case OPCODE_RMS_QKV_MatVecRopeAppend:
      rms_qkv_rope_append(g, sm, item);
      break;
    case OPCODE_PartialAttention:
      attention_partial(g, sm, item);
      break;
    case OPCODE_AttentionReduction:
      attention_reduction(g, sm, item);
      break;
    case OPCODE_O_ProjResidual:
      matvec_residual(g, sm, g.o_weights, HIDDEN_DIM, g.attn_out,
                 OPCODE_AttentionReduction, NUM_ATTENTION_HEADS, OPCODE_O_ProjResidual, item);
      break;
    case OPCODE_RMS_DoubleMatVecSiLU:
      rms_upgate_silu(g, sm, item);
      break;
    case OPCODE_DownProjResidual:
      matvec_residual(g, sm, g.down_weights, INTERMEDIATE_DIM, g.silu_out,
                 OPCODE_RMS_DoubleMatVecSiLU, HIDDEN_BLOCKS, OPCODE_DownProjResidual, item);
      break;
    case OPCODE_RMS_LM_Head:
      rms_lm_head(g, sm, item);
      break;
    default:  // no-op
      break;
  }
}

// Persistent kernel: each work-group interprets its own instruction queue
void megakernel(const Globals &g, Smem &sm, const sycl::nd_item<1> &item)
{
  const int worker = item.get_group(0);
  const int tid = item.get_local_id(0);

#ifdef TIMING_RECORD
  if (tid == 0) sm.start_clock = device_clock();
#endif
  for (int i = tid; i < TIMING_WIDTH; i += NUM_THREADS) sm.timings[i] = 0;
  block_barrier(item);

  for (int n = 0; n < g.num_instructions; n++) {
    const int *instruction = g.instructions + ((size_t)worker * g.num_instructions + n) * INSTRUCTION_WIDTH;
    if (tid < INSTRUCTION_WIDTH) sm.instruction[tid] = instruction[tid];
    block_barrier(item);

    if (tid == 0) record(sm, TEVENT_CONTROLLER_START);
    dispatch(g, sm, item);

#ifdef TIMING_RECORD
    if (tid == 0) record(sm, TEVENT_CONTROLLER_END);
    store_timings_and_reset(g, sm, n, item);
#endif
    block_barrier(item);
  }
}

// One instruction per work-group (kernel per operation)
void op_kernel(const Globals &g, const int *instructions, Smem &sm, const sycl::nd_item<1> &item)
{
  const int tid = item.get_local_id(0);
  if (tid < INSTRUCTION_WIDTH)
    sm.instruction[tid] = instructions[item.get_group(0) * INSTRUCTION_WIDTH + tid];
  block_barrier(item);
  dispatch(g, sm, item);
}

#endif
