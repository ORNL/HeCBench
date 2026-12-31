/*
 * Training and prediction of gradient boosted decision trees with vector leaves.
 * The kernels are adapted from https://github.com/NVlabs/gbrl (see LICENSE).
 */
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <sycl/sycl.hpp>
#include "kernels.h"
#include "reference.h"

#ifndef MIN_DATA_IN_LEAF
#define MIN_DATA_IN_LEAF 0
#endif
#define LEARNING_RATE 0.1f

typedef std::chrono::steady_clock Clock;

static double elapsed_us(Clock::time_point start)
{
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

template <typename T>
T* device_alloc(sycl::queue &q, size_t n)
{
  T* p = sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
  if (p == nullptr) {
    fprintf(stderr, "Failed to allocate device memory\n");
    exit(1);
  }
  return p;
}

template <typename T>
void upload(sycl::queue &q, T* dst, const std::vector<T>& src)
{
  q.memcpy(dst, src.data(), src.size() * sizeof(T)).wait();
}

template <typename T>
void download(sycl::queue &q, std::vector<T>& dst, const T* src, size_t n)
{
  dst.resize(n);
  q.memcpy(dst.data(), src, n * sizeof(T)).wait();
}

static int n_blocks(size_t items, int threads) { return (int)((items + threads - 1) / threads); }

struct Params {
  int n_samples, n_features, n_outputs, n_bins, max_depth, n_trees;
};

static int max_threads(sycl::queue &q)
{
  const size_t limit = q.get_device().get_info<sycl::info::device::max_work_group_size>();
  return (int)std::min<size_t>(limit, MAX_THREADS_PER_BLOCK);
}

// Copy of a tree ensemble on the device
struct DeviceEnsemble {
  sycl::queue &q;
  int *depths, *features, *first_leaf;
  float *thresholds, *leaf_values;
  unsigned char *directions;

  DeviceEnsemble(sycl::queue &q, size_t trees, size_t leaves, int max_depth, int n_outputs) : q(q)
  {
    depths = device_alloc<int>(q, leaves);
    features = device_alloc<int>(q, leaves * max_depth);
    first_leaf = device_alloc<int>(q, trees);
    thresholds = device_alloc<float>(q, leaves * max_depth);
    leaf_values = device_alloc<float>(q, leaves * n_outputs);
    directions = device_alloc<unsigned char>(q, leaves * max_depth);
  }
  ~DeviceEnsemble()
  {
    sycl::free(depths, q); sycl::free(features, q); sycl::free(first_leaf, q);
    sycl::free(thresholds, q); sycl::free(leaf_values, q); sycl::free(directions, q);
  }
};

static void predict(sycl::queue &q, const DeviceEnsemble& e, bool oblivious, int n_trees, int n_leaves,
                    const float* obs, int n_samples, const Params& p, float lr, float* preds)
{
  const int threads = std::min(max_threads(q), (n_samples + 31) / 32 * 32);
  // The default SYCL index range is signed 32-bit. Case 3 exceeds it
  // with one 1024-thread work-group per greedy leaf.
  const int rows = oblivious ? n_trees : n_leaves;
  for (int first = 0; first < rows; ) {
    const int count = std::min(rows - first, INT_MAX / threads);
    const size_t cond = (size_t)first * p.max_depth;
    if (oblivious)
      predict_oblivious_kernel(q, count, threads,
        obs, e.depths + first, e.features + cond, e.thresholds + cond,
        e.first_leaf + first, e.leaf_values, // first_leaf holds absolute offsets
        n_samples, p.n_features, p.n_outputs, p.max_depth, lr, preds);
    else
      predict_greedy_kernel(q, count, threads,
        obs, e.depths + first, e.features + cond, e.thresholds + cond,
        e.directions + cond, e.leaf_values + (size_t)first * p.n_outputs,
        n_samples, p.n_features, p.n_outputs, p.max_depth, lr, preds);
    first += count;
  }
}

// Train an ensemble. The result is either compared with the CPU reference
// (validate) or the execution time is reported.
static bool train(sycl::queue &q, const Params& p, bool validate, const std::vector<float>& obs,
                  const std::vector<float>& targets, Ensemble& model)
{
  const bool oblivious = model.oblivious;
  const int n = p.n_samples, nf = p.n_features, no = p.n_outputs;
  const int max_nodes = 1 << p.max_depth;
  // splits are evaluated for the nodes above the last level
  const int max_split_nodes = std::max(1, max_nodes / 2);
  const int max_candidates = nf * p.n_bins;
  const size_t max_scores = (size_t)max_split_nodes * max_candidates;
  const int TPB = THREADS_PER_BLOCK;

  // the reduction needs a power-of-two block size that fits in shared memory
  const size_t shared_limit = q.get_device().get_info<sycl::info::device::local_mem_size>();
  const size_t thread_bytes = (2 * no + 2) * sizeof(float);
  int reduce_threads = TPB;
  while (reduce_threads > 1 && reduce_threads * thread_bytes > shared_limit) reduce_threads /= 2;
  if (reduce_threads * thread_bytes > shared_limit) {
    printf("Too many outputs for the shared memory\n");
    exit(1);
  }

  float *d_obs = device_alloc<float>(q, (size_t)n * nf);
  float *d_obs_col = device_alloc<float>(q, (size_t)n * nf);
  float *d_targets = device_alloc<float>(q, (size_t)n * no);
  float *d_preds = device_alloc<float>(q, (size_t)n * no);
  float *d_bias = device_alloc<float>(q, no);
  float *d_grads = device_alloc<float>(q, (size_t)n * no);
  int *d_indices = device_alloc<int>(q, (size_t)n * nf);
  float *d_bin_values = device_alloc<float>(q, max_candidates);
  int *d_bin_counts = device_alloc<int>(q, nf);
  int *d_bin_offsets = device_alloc<int>(q, nf + 1);
  int *d_cand_feature = device_alloc<int>(q, max_candidates);
  float *d_cand_value = device_alloc<float>(q, max_candidates);
  float *d_gains = device_alloc<float>(q, max_scores);
  float *d_sums = oblivious ? nullptr : device_alloc<float>(q, max_scores * 2 * no);
  int *d_counts = oblivious ? nullptr : device_alloc<int>(q, max_scores * 2);
  int *d_best_index = device_alloc<int>(q, max_nodes);
  float *d_best_gain = device_alloc<float>(q, max_nodes);
  int *d_samples = device_alloc<int>(q, n), *d_new_samples = device_alloc<int>(q, n);
  int *d_sample_node = device_alloc<int>(q, n), *d_new_sample_node = device_alloc<int>(q, n);
  int *d_node_start = device_alloc<int>(q, max_nodes), *d_node_count = device_alloc<int>(q, max_nodes);
  int *d_node_split = device_alloc<int>(q, max_nodes), *d_node_child = device_alloc<int>(q, max_nodes);
  int *d_counters = device_alloc<int>(q, 2 * max_nodes);
  int *d_paths = device_alloc<int>(q, (size_t)max_split_nodes * p.max_depth);
  DeviceEnsemble d_tree(q, 1, max_nodes, p.max_depth, no);

  upload(q, d_obs, obs);
  upload(q, d_targets, targets);

  std::vector<int> identity(n), bin_counts, bin_offsets(nf + 1), cand_feature, best_index, counters;
  std::vector<float> cand_value, best_gain, first_values;
  std::vector<std::vector<Node>> levels, first_levels;
  for (int i = 0; i < n; i++) identity[i] = i;

  double split_time = 0;
  q.wait();
  auto train_start = Clock::now();

  // GBRL fit: the initial prediction is the target mean. Treat the whole
  // batch as one leaf and use the same 32-way reduction as the column mean.
  upload(q, d_samples, identity);
  upload(q, d_node_start, std::vector<int>{0});
  upload(q, d_node_count, std::vector<int>{n});
  leaf_value_kernel(q, no, 32, d_targets, d_samples, d_node_start, d_node_count, no, d_bias);
  download(q, model.bias, d_bias, no);
  init_predictions_kernel(q, d_bias, no, (size_t)n * no, d_preds);

  // The training batch is fixed across boosting iterations.
  auto start = Clock::now();
  transpose_kernel(q, n_blocks((size_t)n * nf, TPB), TPB, d_obs, d_obs_col, n, nf);
  bitonic_sort_kernel(q, nf, TPB, d_obs_col, d_indices, n);
  quantile_kernel(q, nf, p.n_bins,
    d_obs_col, d_indices, n, p.n_bins, d_bin_values, d_bin_counts);
  download(q, bin_counts, d_bin_counts, nf);
  bin_offsets[0] = 0;
  for (int f = 0; f < nf; f++) bin_offsets[f+1] = bin_offsets[f] + bin_counts[f];
  const int nc = bin_offsets[nf];
  upload(q, d_bin_offsets, bin_offsets);
  pack_candidates_kernel(q, nf, p.n_bins,
    d_bin_values, d_bin_offsets, p.n_bins, d_cand_feature, d_cand_value);
  download(q, cand_feature, d_cand_feature, nc);
  download(q, cand_value, d_cand_value, nc);
  const double bin_time = elapsed_us(start);

  for (int t = 0; t < p.n_trees; t++) {
    gradient_kernel(q, n_blocks((size_t)n * no, TPB), TPB, d_preds, d_targets, n * no, d_grads);
    upload(q, d_samples, identity);
    q.memset(d_sample_node, 0, sizeof(int) * n);

    Node root = {};
    root.count = n;
    root.split = root.child = root.leaf = -1;
    levels.assign(1, std::vector<Node>(1, root));

    for (int depth = 0; depth < p.max_depth; depth++) {
      std::vector<Node>& nodes = levels[depth];
      const int nn = (int)nodes.size();
      std::vector<int> node_start(nn), node_count(nn), node_split(nn, -1), node_child(nn, -1);
      for (int k = 0; k < nn; k++) {
        node_start[k] = nodes[k].start;
        node_count[k] = nodes[k].count;
      }
      upload(q, d_node_start, node_start);
      upload(q, d_node_count, node_count);

      // Oblivious nodes share the entire sequence of splits.
      const int n_best = oblivious ? 1 : nn;
      if (depth > 0) {
        std::vector<int> paths;
        paths.reserve(n_best * depth);
        for (int k = 0; k < n_best; k++)
          paths.insert(paths.end(), nodes[k].path.begin(), nodes[k].path.end());
        upload(q, d_paths, paths);
      }

      // score all candidates
      q.wait();
      start = Clock::now();
      const int n_scores = nn * nc;
      if (oblivious) {
        split_reduce_kernel(q, n_scores, reduce_threads,
          d_obs_col, d_grads, d_samples, d_node_start, d_node_count, d_cand_feature, d_cand_value,
          n, nc, no, MIN_DATA_IN_LEAF, d_gains);
        sum_gains_kernel(q, n_blocks(nc, TPB), TPB, d_gains, nn, nc);
      } else {
        q.memset(d_sums, 0, sizeof(float) * n_scores * 2 * no);
        q.memset(d_counts, 0, sizeof(int) * n_scores * 2);
        const size_t blocks = ((size_t)n * nc + TPB - 1) / TPB;
        split_sum_kernel(q, (int)std::min<size_t>(blocks, 1 << 20), TPB,
          d_obs_col, d_grads, d_samples, d_sample_node, d_cand_feature, d_cand_value,
          n, nc, no, d_sums, d_counts);
        split_gain_kernel(q, n_blocks(n_scores, TPB), TPB,
          d_sums, d_counts, n_scores, no, depth, MIN_DATA_IN_LEAF, d_gains);
      }
      best_split_kernel(q, n_best, TPB, d_gains, d_paths, depth, nc, d_best_index, d_best_gain);
      download(q, best_index, d_best_index, n_best);
      download(q, best_gain, d_best_gain, n_best);
      split_time += elapsed_us(start);

      // create the children
      std::vector<Node> children;
      for (int k = 0; k < nn; k++) {
        const int b = oblivious ? 0 : k;
        if (best_index[b] < 0 || (!oblivious && (nodes[k].count == 0 || !(best_gain[b] >= 0.f)))) continue;
        Node& node = nodes[k];
        node.split = node_split[k] = best_index[b];
        node.gain = best_gain[b];
        node.child = node_child[k] = (int)children.size();
        for (int side = 0; side < 2; side++) {
          Node c = node;
          c.split = c.child = c.leaf = -1;
          c.path.push_back(node.split);
          c.path_direction.push_back(side);
          children.push_back(c);
        }
      }
      if (children.empty()) break;

      upload(q, d_node_split, node_split);
      upload(q, d_node_child, node_child);
      q.memset(d_counters, 0, sizeof(int) * 2 * nn);
      partition_kernel(q, n_blocks(n, TPB), TPB,
        d_obs_col, d_samples, d_sample_node, d_node_start, d_node_count, d_node_split,
        d_node_child, d_cand_feature, d_cand_value, n, d_counters, d_new_samples, d_new_sample_node);
      std::swap(d_samples, d_new_samples);
      std::swap(d_sample_node, d_new_sample_node);
      download(q, counters, d_counters, 2 * nn);
      for (int k = 0; k < nn; k++) {
        if (node_child[k] < 0) continue;
        Node &l = children[node_child[k]], &r = children[node_child[k] + 1];
        l.start = nodes[k].start;
        l.count = counters[2*k];
        r.start = l.start + l.count;
        r.count = counters[2*k+1];
      }
      levels.push_back(children);
    }

    // collect the leaves
    const int first_leaf = model.n_leaves();
    const size_t first_row = model.depths.size();
    std::vector<int> leaf_start, leaf_count;
    for (auto& nodes : levels) {
      for (Node& node : nodes) {
        if (node.split >= 0) continue;
        node.leaf = (int)leaf_start.size();
        leaf_start.push_back(node.start);
        leaf_count.push_back(node.count);
        if (oblivious && node.leaf > 0) continue; // the leaves share the conditions
        append_path(model, node, cand_feature, cand_value);
      }
    }
    const int nl = (int)leaf_start.size();
    upload(q, d_node_start, leaf_start);
    upload(q, d_node_count, leaf_count);
    leaf_value_kernel(q, nl * no, TPB,
      d_grads, d_samples, d_node_start, d_node_count, no, d_tree.leaf_values);
    std::vector<float> values;
    download(q, values, d_tree.leaf_values, (size_t)nl * no);
    model.leaf_values.insert(model.leaf_values.end(), values.begin(), values.end());
    model.first_leaf.push_back(first_leaf);

    // add the new tree to the predictions
    const size_t rows = model.depths.size() - first_row, first_cond = first_row * p.max_depth;
    q.memcpy(d_tree.depths, &model.depths[first_row], rows * sizeof(int));
    q.memcpy(d_tree.features, model.features.data() + first_cond, rows * p.max_depth * sizeof(int));
    q.memcpy(d_tree.thresholds, model.thresholds.data() + first_cond, rows * p.max_depth * sizeof(float));
    q.memcpy(d_tree.directions, model.directions.data() + first_cond, rows * p.max_depth);
    q.memset(d_tree.first_leaf, 0, sizeof(int));
    predict(q, d_tree, oblivious, 1, nl, d_obs, n, p, model.lr, d_preds);

    if (validate && t == 0) {
      first_levels = levels;
      first_values = values;
    }
  }
  q.wait();
  const double train_time = elapsed_us(train_start);

  bool ok = true;
  if (!validate) {
    printf("Average binning time per tree: %f (us)\n", bin_time / p.n_trees);
    printf("Average split scoring time per tree: %f (us)\n", split_time / p.n_trees);
    printf("Average training time per tree: %f (us)\n", train_time / p.n_trees);
  } else {
    std::vector<float> preds, grads(targets.size());
    for (size_t i = 0; i < targets.size(); i++) grads[i] = model.bias[i % no] - targets[i];
    std::vector<int> cf;
    std::vector<float> cv;
    reference_candidates(obs, n, nf, p.n_bins, cf, cv);
    ok = cf == cand_feature && cv == cand_value;
    if (!ok) printf("Split candidates mismatch\n");
    else ok = check_tree(first_levels, oblivious, first_values.data(), obs, grads, n, nf, no,
                         p.max_depth, MIN_DATA_IN_LEAF, cf, cv);

    ok &= check_bias(targets, model.bias, n);

    // the gradients of the last tree are still on the device
    if (ok && p.n_trees > 1) {
      download(q, grads, d_grads, (size_t)n * no);
      ok = check_tree(levels, oblivious, &model.leaf_values[(size_t)model.first_leaf.back() * no],
                      obs, grads, n, nf, no, p.max_depth, MIN_DATA_IN_LEAF, cf, cv);
    }

    download(q, preds, d_preds, (size_t)n * no);
    ok &= check_predictions(model, 1, model.lr, obs, preds, n, nf, 1000);
    ok &= check_training_error(model, targets, preds);
  }

  sycl::free(d_obs, q); sycl::free(d_obs_col, q); sycl::free(d_targets, q); sycl::free(d_preds, q);
  sycl::free(d_grads, q); sycl::free(d_indices, q); sycl::free(d_bin_values, q); sycl::free(d_bin_counts, q);
  sycl::free(d_bin_offsets, q); sycl::free(d_cand_feature, q); sycl::free(d_cand_value, q);
  sycl::free(d_gains, q); sycl::free(d_sums, q); sycl::free(d_counts, q);
  sycl::free(d_best_index, q); sycl::free(d_best_gain, q);
  sycl::free(d_samples, q); sycl::free(d_new_samples, q); sycl::free(d_sample_node, q); sycl::free(d_new_sample_node, q);
  sycl::free(d_node_start, q); sycl::free(d_node_count, q); sycl::free(d_node_split, q); sycl::free(d_node_child, q);
  sycl::free(d_counters, q); sycl::free(d_paths, q); sycl::free(d_bias, q);
  return ok;
}

// Repeat the trained trees to reach the size of a production ensemble. The
// learning rate is scaled so that the predictions are those of the trained model.
static bool predict_ensemble(sycl::queue &q, const Params& p, bool validate, const Ensemble& model, int ensemble_trees,
                             const std::vector<float>& obs, int n, int repeat)
{
  const int no = p.n_outputs;
  const int copies = (ensemble_trees - 1) / model.n_trees() + 1;
  const size_t trees = (size_t)copies * model.n_trees();
  const size_t leaves = (size_t)copies * model.n_leaves();
  const float lr = model.lr / copies;

  DeviceEnsemble e(q, trees, leaves, p.max_depth, no);
  const size_t rows = model.depths.size();
  std::vector<int> first_leaf(model.first_leaf);
  for (int c = 0; c < copies; c++) {
    const size_t r = c * rows, conds = rows * p.max_depth;
    q.memcpy(e.depths + r, model.depths.data(), rows * sizeof(int));
    q.memcpy(e.features + c * conds, model.features.data(), conds * sizeof(int));
    q.memcpy(e.thresholds + c * conds, model.thresholds.data(), conds * sizeof(float));
    q.memcpy(e.directions + c * conds, model.directions.data(), conds);
    q.memcpy(e.leaf_values + c * model.leaf_values.size(), model.leaf_values.data(),
             model.leaf_values.size() * sizeof(float));
    q.memcpy(e.first_leaf + (size_t)c * model.n_trees(), first_leaf.data(),
             first_leaf.size() * sizeof(int));
    q.wait(); // first_leaf is modified below
    for (int& f : first_leaf) f += model.n_leaves();
  }
  float *d_obs = device_alloc<float>(q, obs.size());
  float *d_preds = device_alloc<float>(q, (size_t)n * no);
  float *d_bias = device_alloc<float>(q, no);
  upload(q, d_obs, obs);
  upload(q, d_bias, model.bias);

  if (validate) repeat = 1;
  q.wait();
  auto start = Clock::now();
  for (int i = 0; i < repeat; i++) {
    init_predictions_kernel(q, d_bias, no, (size_t)n * no, d_preds);
    predict(q, e, model.oblivious, (int)trees, (int)leaves, d_obs, n, p, lr, d_preds);
  }
  q.wait();
  const double time = elapsed_us(start);
  if (!validate)
    printf("Average prediction time (%zu trees, %zu leaves): %f (us)\n", trees, leaves, time / repeat);

  bool ok = true;
  if (validate) {
    std::vector<float> preds;
    download(q, preds, d_preds, (size_t)n * no);
    ok = check_predictions(model, copies, lr, obs, preds, n, p.n_features, 1000);
  }
  sycl::free(d_obs, q);
  sycl::free(d_preds, q);
  sycl::free(d_bias, q);
  return ok;
}

// Even features are continuous, odd features are bytes as in the RAM of an Atari console
static void generate(std::mt19937& gen, int n, int nf, std::vector<float>& obs)
{
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_int_distribution<int> byte(0, 255);
  obs.resize((size_t)n * nf);
  for (int i = 0; i < n; i++)
    for (int f = 0; f < nf; f++)
      obs[(size_t)i * nf + f] = (f & 1) ? (float)byte(gen) : normal(gen);
}

int main(int argc, char* argv[])
{
  if (argc != 10) {
    printf("Usage: %s <training samples> <features> <outputs> <bins> <tree depth> "
           "<training trees> <ensemble trees> <prediction samples> <repeat>\n", argv[0]);
    return 1;
  }
  Params p;
  p.n_samples = atoi(argv[1]);
  p.n_features = atoi(argv[2]);
  p.n_outputs = atoi(argv[3]);
  p.n_bins = atoi(argv[4]);
  p.max_depth = atoi(argv[5]);
  p.n_trees = atoi(argv[6]);
  const int ensemble_trees = atoi(argv[7]);
  const int predict_samples = atoi(argv[8]);
  const int repeat = atoi(argv[9]);

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  if (p.n_samples < 1 || p.n_features < 1 || p.n_outputs < 1 || p.n_bins < 1 ||
      p.n_bins > max_threads(q) || p.max_depth < 1 || p.max_depth > 12 ||
      p.n_trees < 1 || ensemble_trees < 1 || predict_samples < 1 || repeat < 1) {
    printf("Invalid arguments: all must be positive, bins <= %d and tree depth <= 12\n",
           max_threads(q));
    return 1;
  }
  // sizes that are passed to the kernels as int
  const double max_leaves = (double)((ensemble_trees - 1) / p.n_trees + 1) * p.n_trees * (1 << p.max_depth);
  if ((double)p.n_features * p.n_bins * (1 << p.max_depth) > INT_MAX ||
      (double)p.n_samples * p.n_outputs > INT_MAX || max_leaves > INT_MAX) {
    printf("The problem size is too large\n");
    return 1;
  }

  std::mt19937 gen(19937);
  std::vector<float> obs, predict_obs, targets((size_t)p.n_samples * p.n_outputs);
  generate(gen, p.n_samples, p.n_features, obs);
  generate(gen, predict_samples, p.n_features, predict_obs);
  for (int i = 0; i < p.n_samples; i++) {
    const float* x = &obs[(size_t)i * p.n_features];
    for (int d = 0; d < p.n_outputs; d++) {
      const int a = (2 * d) % p.n_features, b = (2 * d + 1) % p.n_features;
      targets[(size_t)i * p.n_outputs + d] = sinf(x[a]) + (x[b] > 100.f ? 0.5f : -0.5f);
    }
  }

  auto new_model = [&](bool oblivious) {
    Ensemble m;
    m.oblivious = oblivious;
    m.max_depth = p.max_depth;
    m.n_outputs = p.n_outputs;
    m.lr = LEARNING_RATE;
    return m;
  };
  const char* names[2] = {"Greedy", "Oblivious"};
  Ensemble models[2] = {new_model(false), new_model(true)};

  // compare the results of the GPU and the CPU before measuring performance
  bool ok = true;
  for (int i = 0; i < 2; i++) {
    printf("Validating %s trees\n", names[i]);
    ok &= train(q, p, true, obs, targets, models[i]);
    ok &= predict_ensemble(q, p, true, models[i], ensemble_trees, predict_obs, predict_samples, 1);
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  if (!ok) return 1;

  for (int i = 0; i < 2; i++) {
    printf("Benchmarking %s trees\n", names[i]);
    Ensemble m = new_model(i);
    train(q, p, false, obs, targets, m);
    predict_ensemble(q, p, false, models[i], ensemble_trees, predict_obs, predict_samples, repeat);
  }
  return 0;
}
