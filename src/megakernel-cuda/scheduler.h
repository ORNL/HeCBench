#ifndef MEGAKERNEL_SCHEDULER_H
#define MEGAKERNEL_SCHEDULER_H

// Host-side instruction scheduler for the latency megakernel
// (megakernels/scheduler.py and megakernels/demos/latency/scheduler.py)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <queue>
#include <utility>
#include <vector>
#include "config.h"

struct DagNode {
  std::vector<int> words;     // serialized instruction, opcode first
  double cost;
  int layer;
  std::vector<int> deps;
  std::vector<int> children;
};

struct Schedule {
  std::vector<DagNode> nodes; // topological order
  int num_workers;
  int num_partitions;
};

// Python's round() rounds half to even
static inline int py_round(double x) { return (int)std::nearbyint(x); }

static inline int add_node(Schedule &s, std::vector<int> words, double cost, int layer,
                           const std::vector<int> &deps) {
  DagNode n;
  n.words = std::move(words);
  n.cost = cost;
  n.layer = layer;
  n.deps = deps;
  s.nodes.push_back(n);
  return (int)s.nodes.size() - 1;
}

static void make_dag_layer(Schedule &s, int layer, int pos_id,
                           std::vector<int> &prev_outputs)
{
  const int sm_count = s.num_workers;
  const int num_partitions = s.num_partitions;

  // qkv: contiguous output blocks per worker
  std::vector<int> qkv_nodes;
  std::vector<int> qkv_block_owner(QKV_BLOCKS, -1);
  const double qkv_blocks_per_sm = (double)QKV_BLOCKS / sm_count;
  for (int sm = 0; sm < sm_count; sm++) {
    int start = py_round(sm * qkv_blocks_per_sm);
    int end = py_round((sm + 1) * qkv_blocks_per_sm);
    if (start >= end) continue;
    int id = add_node(s, {OPCODE_RMS_QKV_MatVecRopeAppend, layer, start, end},
                      (double)(end - start) * MATVEC_BLOCK_SIZE * HIDDEN_DIM,
                      layer, prev_outputs);
    for (int b = start; b < end; b++) qkv_block_owner[b] = id;
    qkv_nodes.push_back(id);
  }

  // partial attention: the kernel waits on the Q, K and V head barriers, so
  // all producers of those blocks are dependencies
  std::vector<int> partial_nodes;
  const int dims_per_block = HEAD_DIM / MATVEC_BLOCK_SIZE;
  const int seq_len = pos_id + 1;
  for (int kv_head = 0; kv_head < NUM_KV_HEADS; kv_head++) {
    for (int p = 0; p < num_partitions; p++) {
      std::vector<int> deps;
      std::vector<int> heads;
      for (int h = 0; h < GQA_RATIO; h++) heads.push_back(kv_head * GQA_RATIO + h);
      heads.push_back(NUM_ATTENTION_HEADS + kv_head);
      heads.push_back(NUM_ATTENTION_HEADS + NUM_KV_HEADS + kv_head);
      for (int head : heads) {
        for (int b = head * dims_per_block; b < (head + 1) * dims_per_block; b++) {
          int owner = qkv_block_owner[b];
          bool found = false;
          for (int d : deps) if (d == owner) found = true;
          if (!found) deps.push_back(owner);
        }
      }
      int id = add_node(s, {OPCODE_PartialAttention, layer, kv_head, num_partitions, p},
                        (double)seq_len / num_partitions * HEAD_DIM * 2, layer, deps);
      partial_nodes.push_back(id);
    }
  }

  // attention reduction (one instruction per group of query heads)
  std::vector<int> attn_out_nodes = partial_nodes;
  if (num_partitions > 1) {
    attn_out_nodes.clear();
    for (int head_start = 0; head_start < NUM_ATTENTION_HEADS; head_start += GQA_RATIO) {
      const int kv_head = head_start / GQA_RATIO;
      std::vector<int> deps(partial_nodes.begin() + (size_t)kv_head * num_partitions,
                            partial_nodes.begin() + (size_t)(kv_head + 1) * num_partitions);
      std::vector<int> words = {OPCODE_AttentionReduction, layer, head_start,
                                num_partitions, 1, num_partitions};
      for (int p = 0; p < num_partitions; p++) words.push_back(p);
      words.push_back(0); // output_partial_idx (terminal reduction)
      int id = add_node(s, words, (double)num_partitions * HEAD_DIM * GQA_RATIO, layer, deps);
      attn_out_nodes.push_back(id);
    }
  }

  // o_proj + residual: one output block per instruction
  std::vector<int> o_proj_nodes;
  for (int b = 0; b < HIDDEN_BLOCKS; b++) {
    int id = add_node(s, {OPCODE_O_ProjResidual, layer, b, b + 1, 0},
                      (double)MATVEC_BLOCK_SIZE * HIDDEN_DIM, layer, attn_out_nodes);
    o_proj_nodes.push_back(id);
  }

  // rms + up/gate + silu: strided output blocks per worker
  std::vector<int> upgate_nodes;
  const int max_idxs = INSTRUCTION_WIDTH - 3;
  for (int sm = 0; sm < sm_count; sm++) {
    std::vector<int> idxs;
    for (int b = sm; b < INTERMEDIATE_BLOCKS; b += sm_count) idxs.push_back(b);
    for (size_t i = 0; i < idxs.size(); i += max_idxs) {
      size_t n = std::min(idxs.size() - i, (size_t)max_idxs);
      std::vector<int> words = {OPCODE_RMS_DoubleMatVecSiLU, layer, (int)n};
      for (size_t k = 0; k < n; k++) words.push_back(idxs[i + k]);
      int id = add_node(s, words, (double)n * MATVEC_BLOCK_SIZE * HIDDEN_DIM * 2,
                        layer, o_proj_nodes);
      upgate_nodes.push_back(id);
    }
  }

  // down_proj + residual: jobs are (reduction column, output block) pairs
  std::vector<int> downproj_nodes;
  std::vector<std::pair<int,int>> jobs;
  for (int col = 0; col < DOWN_COL_SPLITS; col++)
    for (int b = 0; b < HIDDEN_BLOCKS; b++)
      jobs.push_back({col, b});
  int num_assigned_jobs = 0;
  for (int sm = 0; sm < sm_count; sm++) {
    int jobs_left = (int)jobs.size() - num_assigned_jobs;
    if (jobs_left == 0) break;
    int sms_left = sm_count - sm;
    int jobs_for_this_sm = py_round((double)jobs_left / sms_left);
    if (jobs_for_this_sm == 0) continue;
    int col = jobs[num_assigned_jobs].first;
    int start = jobs[num_assigned_jobs].second;
    int n = 0;
    while (n < jobs_for_this_sm && jobs[num_assigned_jobs + n].first == col) n++;
    int id = add_node(s, {OPCODE_DownProjResidual, layer, start, start + n, col},
                      (double)n * MATVEC_BLOCK_SIZE * HIDDEN_DIM, layer, upgate_nodes);
    downproj_nodes.push_back(id);
    num_assigned_jobs += n;
  }
  // An instruction covers a single reduction column, so with fewer workers
  // than reduction columns the jobs left are assigned one column at a time.
  while (num_assigned_jobs < (int)jobs.size()) {
    int col = jobs[num_assigned_jobs].first;
    int start = jobs[num_assigned_jobs].second;
    int n = 0;
    while (num_assigned_jobs + n < (int)jobs.size() && jobs[num_assigned_jobs + n].first == col) n++;
    int id = add_node(s, {OPCODE_DownProjResidual, layer, start, start + n, col},
                      (double)n * MATVEC_BLOCK_SIZE * HIDDEN_DIM, layer, upgate_nodes);
    downproj_nodes.push_back(id);
    num_assigned_jobs += n;
  }

  prev_outputs = downproj_nodes;
}

static Schedule make_dag(int num_layers, int pos_id, int num_partitions, int num_workers)
{
  Schedule s;
  s.num_workers = num_workers;
  s.num_partitions = num_partitions;
  std::vector<int> last_outputs;
  for (int layer = 0; layer < num_layers; layer++)
    make_dag_layer(s, layer, pos_id, last_outputs);

  const double lm_blocks_per_sm = (double)LM_HEAD_BLOCKS / num_workers;
  for (int sm = 0; sm < num_workers; sm++) {
    int start = py_round(sm * lm_blocks_per_sm);
    int end = py_round((sm + 1) * lm_blocks_per_sm);
    if (start >= end) continue;
    add_node(s, {OPCODE_RMS_LM_Head, start, end},
             (double)(end - start) * MATVEC_BLOCK_SIZE * HIDDEN_DIM, num_layers, last_outputs);
  }
  return s;
}

// List scheduling of the DAG onto workers: the most expensive ready
// instruction goes to the worker that becomes idle first
static std::vector<std::vector<int>> assign_dag_to_sms(Schedule &s)
{
  const int n = (int)s.nodes.size();
  std::vector<int> remaining(n);
  for (int i = 0; i < n; i++) {
    remaining[i] = (int)s.nodes[i].deps.size();
    for (int d : s.nodes[i].deps) s.nodes[d].children.push_back(i);
  }

  typedef std::pair<double, int> entry;
  std::priority_queue<entry, std::vector<entry>, std::greater<entry>> sm_heap, ready_heap;
  for (int i = 0; i < s.num_workers; i++) sm_heap.push({0.0, i});
  for (int i = 0; i < n; i++)
    if (remaining[i] == 0) ready_heap.push({-s.nodes[i].cost, i});

  std::vector<std::vector<int>> queues(s.num_workers);
  while (!ready_heap.empty()) {
    int idx = ready_heap.top().second;
    ready_heap.pop();
    entry sm = sm_heap.top();
    sm_heap.pop();
    queues[sm.second].push_back(idx);
    sm_heap.push({sm.first + s.nodes[idx].cost, sm.second});
    for (int c : s.nodes[idx].children)
      if (--remaining[c] == 0) ready_heap.push({-s.nodes[c].cost, c});
  }
  return queues;
}

static void serialize(const DagNode &node, int *dst) {
  if ((int)node.words.size() > INSTRUCTION_WIDTH) {
    printf("Error: instruction exceeds %d words\n", INSTRUCTION_WIDTH);
    exit(1);
  }
  for (int i = 0; i < INSTRUCTION_WIDTH; i++)
    dst[i] = i < (int)node.words.size() ? node.words[i] : 0;
}

// instructions[num_workers][num_instructions][INSTRUCTION_WIDTH], padded with no-ops
static std::vector<int> tensorize_instructions(const Schedule &s,
                                               const std::vector<std::vector<int>> &queues,
                                               int &num_instructions)
{
  num_instructions = 0;
  for (auto &q : queues) num_instructions = std::max(num_instructions, (int)q.size());
  std::vector<int> instructions((size_t)s.num_workers * num_instructions * INSTRUCTION_WIDTH, 0);
  for (int w = 0; w < s.num_workers; w++)
    for (size_t i = 0; i < queues[w].size(); i++)
      serialize(s.nodes[queues[w][i]],
                &instructions[((size_t)w * num_instructions + i) * INSTRUCTION_WIDTH]);
  return instructions;
}

// Instructions of the same layer and opcode form a wave that is launched as
// one kernel in the non-fused (kernel per operation) execution
static std::vector<int> linearize_waves(const Schedule &s, std::vector<int> &wave_offsets)
{
  std::vector<int> instructions(s.nodes.size() * INSTRUCTION_WIDTH);
  wave_offsets.clear();
  for (size_t i = 0; i < s.nodes.size(); i++) {
    serialize(s.nodes[i], &instructions[i * INSTRUCTION_WIDTH]);
    if (i == 0 || s.nodes[i].layer != s.nodes[i-1].layer ||
        s.nodes[i].words[0] != s.nodes[i-1].words[0])
      wave_offsets.push_back((int)i);
  }
  wave_offsets.push_back((int)s.nodes.size());
  return instructions;
}

#endif
