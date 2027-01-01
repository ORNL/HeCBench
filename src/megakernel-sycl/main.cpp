#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>
#include "kernels.h"
#include "reference.h"
#include "scheduler.h"

// A sub-group holds one warp of LANES work-items (wave32 devices) or two of
// them (wave64 devices); the kernels only shuffle inside a warp.
// The compilers reject a sub-group size the target cannot provide, even in the
// instantiation that is never launched, so clamp it to the device wave size.
template <int SG>
constexpr int device_sub_group_size() {
#if defined(__NVPTX__)
  return 32;
#elif defined(__AMDGCN__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
  return 32;   // RDNA
#elif defined(__AMDGCN__)
  return 64;   // GCN, CDNA
#else
  return SG;
#endif
}

template <int SG>
void launch_megakernel(sycl::queue &q, const Globals &g, int num_workers) {
  static_assert(SG % LANES == 0, "sub-group size must be a multiple of LANES");
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<Smem, 1> smem(sycl::range<1>(1), cgh);
    cgh.parallel_for(
      sycl::nd_range<1>(sycl::range<1>((size_t)num_workers * NUM_THREADS),
                        sycl::range<1>(NUM_THREADS)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(NUM_THREADS),
                                    sycl::reqd_sub_group_size(device_sub_group_size<SG>())]] {
        megakernel(g, smem[0], item);
    });
  });
}

template <int SG>
void launch_op_kernel(sycl::queue &q, const Globals &g, const int *wave, int count) {
  static_assert(SG % LANES == 0, "sub-group size must be a multiple of LANES");
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<Smem, 1> smem(sycl::range<1>(1), cgh);
    cgh.parallel_for(
      sycl::nd_range<1>(sycl::range<1>((size_t)count * NUM_THREADS),
                        sycl::range<1>(NUM_THREADS)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(NUM_THREADS),
                                    sycl::reqd_sub_group_size(device_sub_group_size<SG>())]] {
        op_kernel(g, wave, smem[0], item);
    });
  });
}

template <typename T>
T *to_device(const std::vector<T> &h, sycl::queue &q) {
  T *d = sycl::malloc_device<T>(h.size(), q);
  q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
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

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  // wave32 (NVIDIA, Intel, RDNA) or wave64 (CDNA): prefer 32 when supported
  const auto sg_sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  int sub_group_size = 0;
  for (auto s : sg_sizes) {
    if (s == 32) sub_group_size = 32;
    else if (s == 64 && sub_group_size == 0) sub_group_size = 64;
  }
  if (sub_group_size == 0) {
    printf("The device supports neither 32 nor 64 work-item sub-groups\n");
    return 1;
  }
  printf("Sub-group size: %d\n", sub_group_size);

  // The persistent work-groups wait on each other, so all of them must be
  // resident. A work-group of at most max_work_group_size work-items on each
  // compute unit is resident, if it fits in the local memory. The number of
  // compute units is not max_compute_units on all the devices (it is the
  // number of EUs on Intel GPUs, for example), so the extension is used.
  if ((int)q.get_device().get_info<sycl::info::device::max_work_group_size>() < NUM_THREADS ||
      q.get_device().get_info<sycl::info::device::local_mem_size>() < sizeof(Smem)) {
    printf("The device cannot run work-groups of %d work-items with %zu bytes of local memory\n",
           NUM_THREADS, sizeof(Smem));
    return 1;
  }
#ifdef SYCL_EXT_ONEAPI_NUM_COMPUTE_UNITS
  const int num_compute_units = (int)q.get_device().get_info<sycl::ext::oneapi::info::device::num_compute_units>();
#else
  const int num_compute_units = q.get_device().get_info<sycl::info::device::max_compute_units>();
#endif
  const int num_workers = argc > 5 ? atoi(argv[5]) : num_compute_units;
  const int max_attn_partials = rounded_max_attn_partials(num_workers);

  if (num_layers < 1 || pos_id < 0 || repeat < 0 || num_workers < 1 ||
      num_partitions < 1 || num_partitions > MAX_ATTN_PARTITIONS ||
      num_partitions > max_attn_partials ||
      GQA_RATIO * max_attn_partials > ATTN_SCRATCH) {
    printf("Invalid arguments\n");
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
  g.bar = to_device(std::vector<int>(bar_size, 0), q);
  g.instructions = to_device(instructions, q);
  g.num_instructions = num_instructions;
#ifdef TIMING_RECORD
  const size_t timings_size = (size_t)num_workers * num_instructions * TIMING_WIDTH;
  g.timings = to_device(std::vector<int>(timings_size, 0), q);
#else
  g.timings = nullptr;
#endif
  g.qkv_weights = to_device(qkv_weights, q);
  g.attn_norm_weights = to_device(attn_norm_weights, q);
  g.o_weights = to_device(o_weights, q);
  g.mlp_norm_weights = to_device(mlp_norm_weights, q);
  g.up_weights = to_device(up_weights, q);
  g.gate_weights = to_device(gate_weights, q);
  g.down_weights = to_device(down_weights, q);
  g.lm_head_norm_weights = to_device(lm_head_norm_weights, q);
  g.lm_head_weights = to_device(lm_head_weights, q);
  g.k_cache = to_device(k_cache, q);
  g.v_cache = to_device(v_cache, q);
  g.rope_cos = to_device(rope_cos, q);
  g.rope_sin = to_device(rope_sin, q);
  g.hidden_states = to_device(hidden, q);
  g.q_post_rope = to_device(std::vector<bf16_t>(HIDDEN_DIM, 0), q);
  g.attn_out = to_device(std::vector<bf16_t>(HIDDEN_DIM, 0), q);
  g.attn_lse_intermediates = to_device(std::vector<float>((size_t)NUM_ATTENTION_HEADS * max_attn_partials, 0.f), q);
  g.attn_out_intermediates = to_device(std::vector<float>((size_t)NUM_ATTENTION_HEADS * max_attn_partials * HEAD_DIM, 0.f), q);
  g.residual_partials = to_device(std::vector<bf16_t>((size_t)DOWN_COL_SPLITS * HIDDEN_DIM, 0), q);
  g.residual_counts = to_device(std::vector<int>((size_t)num_layers * HIDDEN_BLOCKS, 0), q);
  g.silu_out = to_device(std::vector<bf16_t>(INTERMEDIATE_DIM, 0), q);
  g.logits = to_device(std::vector<bf16_t>(VOCAB_SIZE, 0), q);
  g.num_layers = num_layers;
  g.max_seq_len = max_seq_len;
  g.max_attn_partials = max_attn_partials;
  g.pos_id = pos_id;
  g.attn_scale = 1.f / sqrtf((float)HEAD_DIM);
  g.rms_norm_eps = RMS_NORM_EPS;
  g.skip_attn_reduction = num_partitions == 1;

  Globals g_ops = g;
  g_ops.timings = nullptr;
  int *d_wave_instructions = to_device(wave_instructions, q);
  bf16_t *d_hidden_input = to_device(hidden, q);

  // each decode step starts from the same hidden states with cleared barriers
  auto reset = [&]() {
    q.memset(g.bar, 0, bar_size * sizeof(int));
    q.memset(g.residual_counts, 0, (size_t)num_layers * HIDDEN_BLOCKS * sizeof(int));
    q.memcpy(g.hidden_states, d_hidden_input, HIDDEN_DIM * sizeof(bf16_t));
    q.wait();
  };
  auto run_megakernel = [&]() {
    if (sub_group_size == 32) launch_megakernel<32>(q, g, num_workers);
    else launch_megakernel<64>(q, g, num_workers);
  };
  auto run_kernels = [&]() {
    for (int w = 0; w < num_waves; w++) {
      const int count = wave_offsets[w + 1] - wave_offsets[w];
      const int *wave = d_wave_instructions + (size_t)wave_offsets[w] * INSTRUCTION_WIDTH;
      if (sub_group_size == 32) launch_op_kernel<32>(q, g_ops, wave, count);
      else launch_op_kernel<64>(q, g_ops, wave, count);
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
    q.wait();
    q.memcpy(h.data(), g.hidden_states, HIDDEN_DIM * sizeof(bf16_t));
    q.memcpy(l.data(), g.logits, VOCAB_SIZE * sizeof(bf16_t));
    q.wait();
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
    q.wait();
  }
  for (int i = 0; i < (repeat > 0 ? 100 : 0); i++) {
    reset();
    run_kernels();
    q.wait();
  }
  double megakernel_time = 0, kernels_time = 0;
  for (int i = 0; i < repeat; i++) {
    reset();
    auto start = std::chrono::steady_clock::now();
    run_megakernel();
    q.wait();
    auto end = std::chrono::steady_clock::now();
    megakernel_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }
  for (int i = 0; i < repeat; i++) {
    reset();
    auto start = std::chrono::steady_clock::now();
    run_kernels();
    q.wait();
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
  q.memcpy(timings.data(), g.timings, timings_size * sizeof(int)).wait();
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
  sycl::free(g.timings, q);
#endif

  sycl::free(g.bar, q);
  sycl::free((void *)g.instructions, q);
  sycl::free((void *)g.qkv_weights, q);
  sycl::free((void *)g.attn_norm_weights, q);
  sycl::free((void *)g.o_weights, q);
  sycl::free((void *)g.mlp_norm_weights, q);
  sycl::free((void *)g.up_weights, q);
  sycl::free((void *)g.gate_weights, q);
  sycl::free((void *)g.down_weights, q);
  sycl::free((void *)g.lm_head_norm_weights, q);
  sycl::free((void *)g.lm_head_weights, q);
  sycl::free(g.k_cache, q);
  sycl::free(g.v_cache, q);
  sycl::free((void *)g.rope_cos, q);
  sycl::free((void *)g.rope_sin, q);
  sycl::free(g.hidden_states, q);
  sycl::free(g.q_post_rope, q);
  sycl::free(g.attn_out, q);
  sycl::free(g.attn_lse_intermediates, q);
  sycl::free(g.attn_out_intermediates, q);
  sycl::free(g.residual_partials, q);
  sycl::free(g.residual_counts, q);
  sycl::free(g.silu_out, q);
  sycl::free(g.logits, q);
  sycl::free(d_wave_instructions, q);
  sycl::free(d_hidden_input, q);
  return ok ? 0 : 1;
}
