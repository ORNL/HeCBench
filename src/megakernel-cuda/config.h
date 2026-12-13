#ifndef MEGAKERNEL_CONFIG_H
#define MEGAKERNEL_CONFIG_H

// Llama-3.2-1B decode step (https://github.com/HazyResearch/Megakernels,
// demos/low-latency-llama)

#define OPCODE_NoOp 0
#define OPCODE_RMS_QKV_MatVecRopeAppend 1
#define OPCODE_PartialAttention 2
#define OPCODE_AttentionReduction 3
#define OPCODE_O_ProjResidual 4
#define OPCODE_RMS_DoubleMatVecSiLU 5
#define OPCODE_DownProjResidual 6
#define OPCODE_RMS_LM_Head 7

#define HIDDEN_DIM 2048
#define INTERMEDIATE_DIM 8192
#define HEAD_DIM 64
#define NUM_ATTENTION_HEADS 32
#define NUM_KV_HEADS 8
#define GQA_RATIO (NUM_ATTENTION_HEADS / NUM_KV_HEADS)
#define QKV_DIM ((NUM_ATTENTION_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM)
#define KV_BLOCK_SIZE 16
#define MATVEC_BLOCK_SIZE 16
#define VOCAB_SIZE 128256
#define ROPE_THETA 500000.0f
#define RMS_NORM_EPS 1e-5f

// output blocks of each matrix-vector product
#define QKV_BLOCKS (QKV_DIM / MATVEC_BLOCK_SIZE)                 // 192
#define K_BLK_START (NUM_ATTENTION_HEADS * HEAD_DIM / MATVEC_BLOCK_SIZE)  // 128
#define V_BLK_START (K_BLK_START + NUM_KV_HEADS * HEAD_DIM / MATVEC_BLOCK_SIZE)  // 160
#define HIDDEN_BLOCKS (HIDDEN_DIM / MATVEC_BLOCK_SIZE)          // 128
#define INTERMEDIATE_BLOCKS (INTERMEDIATE_DIM / MATVEC_BLOCK_SIZE)  // 512
#define LM_HEAD_BLOCKS (VOCAB_SIZE / MATVEC_BLOCK_SIZE)          // 8016
#define DOWN_COL_SPLITS (INTERMEDIATE_DIM / HIDDEN_DIM)          // 4

// barriers: [num_layers][BAR_OPS][BAR_WIDTH]
#define BAR_OPS 10
#define BAR_WIDTH (NUM_ATTENTION_HEADS + 2 * NUM_KV_HEADS)

// virtual machine
#define INSTRUCTION_WIDTH 32
#define TIMING_WIDTH 128
#define NUM_THREADS 512
#define LANES 32
#define NUM_WARPS (NUM_THREADS / LANES)

// the upstream scheduler limits the attention partitions until a reduction
// tree is available; a reduction instruction holds the whole partial list
#define MAX_ATTN_PARTITIONS 24

// shared-memory scratch for the attention ops (floats):
// Q[GQA_RATIO][HEAD_DIM] + O[NUM_WARPS][GQA_RATIO][HEAD_DIM] + M,L[NUM_WARPS][GQA_RATIO]
#define ATTN_SCRATCH (GQA_RATIO * HEAD_DIM * (1 + NUM_WARPS) + 2 * NUM_WARPS * GQA_RATIO)

// timing event convention
#define TEVENT_CONTROLLER_START 0
#define TEVENT_CONTROLLER_END 4
#define TEVENT_AT_GMEM_WAIT 44
#define TEVENT_DONE_GMEM_WAIT 45
#define TEVENT_AT_GMEM_STORE 46
#define TEVENT_DONE_GMEM_STORE 47

// The attention partials buffers use a row width rounded up to a multiple of
// 16, matching ROUNDED_MAX_ATTN_PARTIALS in the attention reduction.
static inline int rounded_max_attn_partials(int num_workers) {
  return ((num_workers + 15) / 16) * 16;
}

#endif
