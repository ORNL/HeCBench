#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda.h>
#include "kernels.h"
#include "reference.h"
#include "scheduler.h"

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err),            \
             __FILE__, __LINE__);                                            \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

template <typename T>
T *to_device(const std::vector<T> &h) {
  T *d;
  CHECK_CUDA(cudaMalloc((void **)&d, h.size() * sizeof(T)));
  CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char *argv[])
{
  if (argc < 5) {
    printf("Usage: %s <number of layers> <position id> <attention partitions> <repeat> "
           "[number of workers]\n", argv[0]);
    return 1;
  }
  const int num_layers = atoi(argv[1]);
  const int pos_id = atoi(argv[2]);
  const int num_partitions = atoi(argv[3]);
  const int repeat = atoi(argv[4]);

  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  const int num_workers = argc > 5 ? atoi(argv[5]) : prop.multiProcessorCount;
  const int max_attn_partials = rounded_max_attn_partials(num_workers);

  if (num_layers < 1 || pos_id < 0 || repeat < 0 || num_workers < 1 ||
      num_partitions < 1 || num_partitions > MAX_ATTN_PARTITIONS ||
      num_partitions > max_attn_partials ||
      GQA_RATIO * max_attn_partials > ATTN_SCRATCH) {
    printf("Invalid arguments\n");
    return 1;
  }

  // the persistent blocks wait on each other, so all of them must be resident
  int blocks_per_sm = 0;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, megakernel, NUM_THREADS, 0));
  if (blocks_per_sm * prop.multiProcessorCount < num_workers) {
    printf("Error: %d workers cannot be resident on the device at the same time\n", num_workers);
    return 1;
  }

  const int max_seq_len = (pos_id + KV_BLOCK_SIZE) / KV_BLOCK_SIZE * KV_BLOCK_SIZE;

  // instruction schedule
  Schedule schedule = make_dag(num_layers, pos_id, num_partitions, num_workers);
  std::vector<std::vector<int>> queues = assign_dag_to_sms(schedule);
  int num_instructions;
  std::vector<int> instructions = tensorize_instructions(schedule, queues, num_instructions);
  std::vector<int> wave_offsets;
  std::vector<int> wave_instructions = linearize_waves(schedule, wave_offsets);
  const int num_waves = (int)wave_offsets.size() - 1;

  printf("Workers: %d, instructions: %zu, instructions per worker: %d, kernels per step: %d\n",
         num_workers, schedule.nodes.size(), num_instructions, num_waves);

  // model
  const size_t qkv_size = (size_t)num_layers * QKV_DIM * HIDDEN_DIM;
  const size_t norm_size = (size_t)num_layers * HIDDEN_DIM;
  const size_t o_size = (size_t)num_layers * HIDDEN_DIM * HIDDEN_DIM;
  const size_t mlp_size = (size_t)num_layers * INTERMEDIATE_DIM * HIDDEN_DIM;
  const size_t lm_head_size = (size_t)VOCAB_SIZE * HIDDEN_DIM;
  const size_t kv_size = (size_t)num_layers * max_seq_len * NUM_KV_HEADS * HEAD_DIM;
  const size_t rope_size = (size_t)max_seq_len * HEAD_DIM;
  const size_t bar_size = (size_t)num_layers * BAR_OPS * BAR_WIDTH;

  std::vector<bf16_t> qkv_weights(qkv_size), attn_norm_weights(norm_size), o_weights(o_size),
      mlp_norm_weights(norm_size), up_weights(mlp_size), gate_weights(mlp_size),
      down_weights(mlp_size), lm_head_norm_weights(HIDDEN_DIM), lm_head_weights(lm_head_size),
      k_cache(kv_size), v_cache(kv_size), hidden(HIDDEN_DIM);
  std::vector<float> rope_cos(rope_size), rope_sin(rope_size);

  const float w_scale = sqrtf(3.f / HIDDEN_DIM);
  const float down_scale = sqrtf(3.f / INTERMEDIATE_DIM);
  init_bf16(qkv_weights.data(), qkv_size, 0.f, w_scale, 1);
  init_bf16(attn_norm_weights.data(), norm_size, 1.f, 0.1f, 2);
  init_bf16(o_weights.data(), o_size, 0.f, w_scale, 3);
  init_bf16(mlp_norm_weights.data(), norm_size, 1.f, 0.1f, 4);
  init_bf16(up_weights.data(), mlp_size, 0.f, w_scale, 5);
  init_bf16(gate_weights.data(), mlp_size, 0.f, w_scale, 6);
  init_bf16(down_weights.data(), mlp_size, 0.f, down_scale, 7);
  init_bf16(lm_head_norm_weights.data(), HIDDEN_DIM, 1.f, 0.1f, 8);
  init_bf16(lm_head_weights.data(), lm_head_size, 0.f, w_scale, 9);
  init_bf16(k_cache.data(), kv_size, 0.f, 1.f, 10);
  init_bf16(v_cache.data(), kv_size, 0.f, 1.f, 11);
  init_bf16(hidden.data(), HIDDEN_DIM, 0.f, 1.f, 12);
  init_rope(rope_cos.data(), rope_sin.data(), max_seq_len);

  HostModel model = {num_layers, max_seq_len, qkv_weights.data(), attn_norm_weights.data(),
                     o_weights.data(), mlp_norm_weights.data(), up_weights.data(),
                     gate_weights.data(), down_weights.data(), lm_head_norm_weights.data(),
                     lm_head_weights.data(), rope_cos.data(), rope_sin.data()};
  // Reference of the decode step in double precision with the bf16 rounding
  // points of the kernels.
  std::vector<bf16_t> ref_hidden(hidden), ref_logits(VOCAB_SIZE);
  {
    std::vector<bf16_t> kc(k_cache), vc(v_cache);
    reference(model, pos_id, kc.data(), vc.data(), ref_hidden.data(), ref_logits.data());
  }
  // The kernels accumulate in fp32 in an order that differs from the
  // reference. Such a difference changes the bf16 value of a few intermediate
  // results by one unit in the last place, and the change propagates through
  // the layers: the error of the outputs grows with the number of layers and
  // does not decrease with the precision of the accumulation, once a few
  // roundings change. The error is measured by adding a relative noise to the
  // matrix-vector products of the reference, large enough to be in this regime.
  double noise_hidden_err = 0, noise_logits_err = 0;
  for (int seed = 1; seed <= 2; seed++) {
    std::vector<bf16_t> kc(k_cache), vc(v_cache), h(hidden), l(VOCAB_SIZE);
    noise_eps = 1.6e-5;
    noise_state = seed * 7919;
    reference(model, pos_id, kc.data(), vc.data(), h.data(), l.data());
    noise_eps = 0;
    noise_hidden_err = std::max(noise_hidden_err, rel_l2_error(h.data(), ref_hidden.data(), HIDDEN_DIM));
    noise_logits_err = std::max(noise_logits_err, rel_l2_error(l.data(), ref_logits.data(), VOCAB_SIZE));
  }

  Globals g;
  g.bar = to_device(std::vector<int>(bar_size, 0));
  g.instructions = to_device(instructions);
  g.num_instructions = num_instructions;
#ifdef TIMING_RECORD
  const size_t timings_size = (size_t)num_workers * num_instructions * TIMING_WIDTH;
  g.timings = to_device(std::vector<int>(timings_size, 0));
#else
  g.timings = nullptr;
#endif
  g.qkv_weights = to_device(qkv_weights);
  g.attn_norm_weights = to_device(attn_norm_weights);
  g.o_weights = to_device(o_weights);
  g.mlp_norm_weights = to_device(mlp_norm_weights);
  g.up_weights = to_device(up_weights);
  g.gate_weights = to_device(gate_weights);
  g.down_weights = to_device(down_weights);
  g.lm_head_norm_weights = to_device(lm_head_norm_weights);
  g.lm_head_weights = to_device(lm_head_weights);
  g.k_cache = to_device(k_cache);
  g.v_cache = to_device(v_cache);
  g.rope_cos = to_device(rope_cos);
  g.rope_sin = to_device(rope_sin);
  g.hidden_states = to_device(hidden);
  g.q_post_rope = to_device(std::vector<bf16_t>(HIDDEN_DIM, 0));
  g.attn_out = to_device(std::vector<bf16_t>(HIDDEN_DIM, 0));
  g.attn_lse_intermediates = to_device(std::vector<float>((size_t)NUM_ATTENTION_HEADS * max_attn_partials, 0.f));
  g.attn_out_intermediates = to_device(std::vector<float>((size_t)NUM_ATTENTION_HEADS * max_attn_partials * HEAD_DIM, 0.f));
  g.residual_partials = to_device(std::vector<bf16_t>((size_t)DOWN_COL_SPLITS * HIDDEN_DIM, 0));
  g.residual_counts = to_device(std::vector<int>((size_t)num_layers * HIDDEN_BLOCKS, 0));
  g.silu_out = to_device(std::vector<bf16_t>(INTERMEDIATE_DIM, 0));
  g.logits = to_device(std::vector<bf16_t>(VOCAB_SIZE, 0));
  g.num_layers = num_layers;
  g.max_seq_len = max_seq_len;
  g.max_attn_partials = max_attn_partials;
  g.pos_id = pos_id;
  g.attn_scale = 1.f / sqrtf((float)HEAD_DIM);
  g.rms_norm_eps = RMS_NORM_EPS;
  g.skip_attn_reduction = num_partitions == 1;

  Globals g_ops = g;
  g_ops.timings = nullptr;
  int *d_wave_instructions = to_device(wave_instructions);
  bf16_t *d_hidden_input = to_device(hidden);

  // each decode step starts from the same hidden states with cleared counters
  auto reset = [&]() {
    CHECK_CUDA(cudaMemset(g.bar, 0, bar_size * sizeof(int)));
    CHECK_CUDA(cudaMemset(g.residual_counts, 0, (size_t)num_layers * HIDDEN_BLOCKS * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(g.hidden_states, d_hidden_input, HIDDEN_DIM * sizeof(bf16_t),
                          cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
  };
  auto run_megakernel = [&]() {
    megakernel<<<num_workers, NUM_THREADS>>>(g);
  };
  auto run_kernels = [&]() {
    for (int w = 0; w < num_waves; w++) {
      const int count = wave_offsets[w + 1] - wave_offsets[w];
      op_kernel<<<count, NUM_THREADS>>>(
          g_ops, d_wave_instructions + (size_t)wave_offsets[w] * INSTRUCTION_WIDTH);
    }
  };

  // One decode step in each mode, run twice. The results must not depend on
  // the order in which the workers execute, so the two runs of a mode must be
  // bitwise identical.
  std::vector<bf16_t> mk_hidden(HIDDEN_DIM), mk_logits(VOCAB_SIZE);
  std::vector<bf16_t> ops_hidden(HIDDEN_DIM), ops_logits(VOCAB_SIZE);
  std::vector<bf16_t> hidden_out(HIDDEN_DIM), logits_out(VOCAB_SIZE);
  bool deterministic = true;
  auto step = [&](bool megakernel_mode, std::vector<bf16_t> &h, std::vector<bf16_t> &l) {
    reset();
    if (megakernel_mode) run_megakernel(); else run_kernels();
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h.data(), g.hidden_states, HIDDEN_DIM * sizeof(bf16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(l.data(), g.logits, VOCAB_SIZE * sizeof(bf16_t), cudaMemcpyDeviceToHost));
  };
  for (int mode = 0; mode < 2; mode++) {
    std::vector<bf16_t> &h = mode == 0 ? mk_hidden : ops_hidden;
    std::vector<bf16_t> &l = mode == 0 ? mk_logits : ops_logits;
    step(mode == 0, h, l);
    step(mode == 0, hidden_out, logits_out);
    deterministic &= bitwise_equal(h.data(), hidden_out.data(), HIDDEN_DIM) &&
                     bitwise_equal(l.data(), logits_out.data(), VOCAB_SIZE);
  }

  // The errors of the device results must be within twice this noise-induced error.
  const double hidden_tol = 2 * noise_hidden_err;
  const double logits_tol = 2 * noise_logits_err;
  printf("Relative L2 error with respect to the fp64 reference (hidden states, logits):\n");
  printf("  reference with noise: %e, %e\n", noise_hidden_err, noise_logits_err);
  bool ok = deterministic;
  for (int mode = 0; mode < 2; mode++) {
    const double he = rel_l2_error((mode == 0 ? mk_hidden : ops_hidden).data(), ref_hidden.data(), HIDDEN_DIM);
    const double le = rel_l2_error((mode == 0 ? mk_logits : ops_logits).data(), ref_logits.data(), VOCAB_SIZE);
    printf("  %-21s %e, %e\n", mode == 0 ? "megakernel:" : "kernel per operation:", he, le);
    ok &= he <= hidden_tol && le <= logits_tol;
  }
  printf("Repeated runs are bitwise identical: %s\n", deterministic ? "yes" : "no");
  const bool same_modes = bitwise_equal(mk_hidden.data(), ops_hidden.data(), HIDDEN_DIM) &&
                          bitwise_equal(mk_logits.data(), ops_logits.data(), VOCAB_SIZE);
  printf("Megakernel and kernel per operation are bitwise identical: %s\n", same_modes ? "yes" : "no");
  ok &= same_modes;
  printf("%s\n", ok ? "PASS" : "FAIL");

  // warm up the clocks and caches before timing
  for (int i = 0; i < (repeat > 0 ? 100 : 0); i++) {
    reset();
    run_megakernel();
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  for (int i = 0; i < (repeat > 0 ? 100 : 0); i++) {
    reset();
    run_kernels();
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  double megakernel_time = 0, kernels_time = 0;
  for (int i = 0; i < repeat; i++) {
    reset();
    auto start = std::chrono::steady_clock::now();
    run_megakernel();
    CHECK_CUDA(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();
    megakernel_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }
  for (int i = 0; i < repeat; i++) {
    reset();
    auto start = std::chrono::steady_clock::now();
    run_kernels();
    CHECK_CUDA(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();
    kernels_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }
  if (repeat > 0) {
    megakernel_time = megakernel_time * 1e-3 / repeat;
    kernels_time = kernels_time * 1e-3 / repeat;
    printf("Average execution time of the megakernel: %f (us), %.1f tokens/s\n",
           megakernel_time, 1e6 / megakernel_time);
    printf("Average execution time of the kernels per operation: %f (us), %.1f tokens/s\n",
           kernels_time, 1e6 / kernels_time);
  }

#ifdef TIMING_RECORD
  // per-opcode instruction latency and global-memory wait in clock cycles
  std::vector<int> timings(timings_size);
  CHECK_CUDA(cudaMemcpy(timings.data(), g.timings, timings_size * sizeof(int), cudaMemcpyDeviceToHost));
  const char *names[] = {"NoOp", "RMS_QKV_MatVecRopeAppend", "PartialAttention",
                         "AttentionReduction", "O_ProjResidual", "RMS_DoubleMatVecSiLU",
                         "DownProjResidual", "RMS_LM_Head"};
  double total[8] = {0}, wait[8] = {0};
  long count[8] = {0};
  for (size_t i = 0; i < (size_t)num_workers * num_instructions; i++) {
    const int op = instructions[i * INSTRUCTION_WIDTH];
    const int *t = &timings[i * TIMING_WIDTH];
    if (op == OPCODE_NoOp) continue;
    total[op] += t[TEVENT_CONTROLLER_END] - t[TEVENT_CONTROLLER_START];
    wait[op] += t[TEVENT_DONE_GMEM_WAIT] - t[TEVENT_AT_GMEM_WAIT];
    count[op]++;
  }
  for (int op = 1; op < 8; op++)
    if (count[op])
      printf("%-26s instructions: %6ld, average cycles: %10.1f, average wait cycles: %10.1f\n",
             names[op], count[op], total[op] / count[op], wait[op] / count[op]);
  CHECK_CUDA(cudaFree(g.timings));
#endif

  CHECK_CUDA(cudaFree(g.bar));
  CHECK_CUDA(cudaFree((void *)g.instructions));
  CHECK_CUDA(cudaFree((void *)g.qkv_weights));
  CHECK_CUDA(cudaFree((void *)g.attn_norm_weights));
  CHECK_CUDA(cudaFree((void *)g.o_weights));
  CHECK_CUDA(cudaFree((void *)g.mlp_norm_weights));
  CHECK_CUDA(cudaFree((void *)g.up_weights));
  CHECK_CUDA(cudaFree((void *)g.gate_weights));
  CHECK_CUDA(cudaFree((void *)g.down_weights));
  CHECK_CUDA(cudaFree((void *)g.lm_head_norm_weights));
  CHECK_CUDA(cudaFree((void *)g.lm_head_weights));
  CHECK_CUDA(cudaFree(g.k_cache));
  CHECK_CUDA(cudaFree(g.v_cache));
  CHECK_CUDA(cudaFree((void *)g.rope_cos));
  CHECK_CUDA(cudaFree((void *)g.rope_sin));
  CHECK_CUDA(cudaFree(g.hidden_states));
  CHECK_CUDA(cudaFree(g.q_post_rope));
  CHECK_CUDA(cudaFree(g.attn_out));
  CHECK_CUDA(cudaFree(g.attn_lse_intermediates));
  CHECK_CUDA(cudaFree(g.attn_out_intermediates));
  CHECK_CUDA(cudaFree(g.residual_partials));
  CHECK_CUDA(cudaFree(g.residual_counts));
  CHECK_CUDA(cudaFree(g.silu_out));
  CHECK_CUDA(cudaFree(g.logits));
  CHECK_CUDA(cudaFree(d_wave_instructions));
  CHECK_CUDA(cudaFree(d_hidden_input));
  return ok ? 0 : 1;
}
