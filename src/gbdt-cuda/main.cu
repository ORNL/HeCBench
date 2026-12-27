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
#include <cuda_runtime.h>
#include "kernels.h"
#include "reference.h"

#ifndef MIN_DATA_IN_LEAF
#define MIN_DATA_IN_LEAF 0
#endif
#define LEARNING_RATE 0.1f

#define CHECK(call)                                                       \
  do {                                                                    \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(1);                                                            \
    }                                                                     \
  } while (0)

typedef std::chrono::steady_clock Clock;

static double elapsed_us(Clock::time_point start)
{
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

template <typename T>
T* device_alloc(size_t n)
{
  T* p;
  CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}

static void device_free(void* p) { CHECK(cudaFree(p)); }

template <typename T>
void upload(T* dst, const std::vector<T>& src)
{
  CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
void download(std::vector<T>& dst, const T* src, size_t n)
{
  dst.resize(n);
  CHECK(cudaMemcpy(dst.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
}

static int n_blocks(size_t items, int threads) { return (int)((items + threads - 1) / threads); }

struct Params {
  int n_samples, n_features, n_outputs, n_bins, max_depth, n_trees;
};

// Copy of a tree ensemble on the device
struct DeviceEnsemble {
  int *depths, *features, *first_leaf;
  float *thresholds, *leaf_values;
  unsigned char *directions;

  DeviceEnsemble(size_t trees, size_t leaves, int max_depth, int n_outputs)
  {
    depths = device_alloc<int>(leaves);
    features = device_alloc<int>(leaves * max_depth);
    first_leaf = device_alloc<int>(trees);
    thresholds = device_alloc<float>(leaves * max_depth);
    leaf_values = device_alloc<float>(leaves * n_outputs);
    directions = device_alloc<unsigned char>(leaves * max_depth);
  }
  ~DeviceEnsemble()
  {
    device_free(depths); device_free(features); device_free(first_leaf);
    device_free(thresholds); device_free(leaf_values); device_free(directions);
  }
};

static void predict(const DeviceEnsemble& e, bool oblivious, int n_trees, int n_leaves,
                    const float* obs, int n_samples, const Params& p, float lr, float* preds)
{
  const int threads = std::min(MAX_THREADS_PER_BLOCK, (n_samples + 31) / 32 * 32);
  if (oblivious)
    predict_oblivious_kernel<<<n_trees, threads>>>(
      obs, e.depths, e.features, e.thresholds, e.first_leaf, e.leaf_values,
      n_samples, p.n_features, p.n_outputs, p.max_depth, lr, preds);
  else
    predict_greedy_kernel<<<n_leaves, threads>>>(
      obs, e.depths, e.features, e.thresholds, e.directions, e.leaf_values,
      n_samples, p.n_features, p.n_outputs, p.max_depth, lr, preds);
  CHECK(cudaGetLastError());
}

// Train an ensemble. The result is either compared with the CPU reference
// (validate) or the execution time is reported.
static bool train(const Params& p, bool validate, const std::vector<float>& obs,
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
  int shared_limit;
  CHECK(cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlock, 0));
  const int thread_bytes = (2 * no + 2) * sizeof(float);
  int reduce_threads = TPB;
  while (reduce_threads > 1 && reduce_threads * thread_bytes > shared_limit) reduce_threads /= 2;
  if (reduce_threads * thread_bytes > shared_limit) {
    printf("Too many outputs for the shared memory\n");
    exit(1);
  }

  float *d_obs = device_alloc<float>((size_t)n * nf);
  float *d_obs_col = device_alloc<float>((size_t)n * nf);
  float *d_targets = device_alloc<float>((size_t)n * no);
  float *d_preds = device_alloc<float>((size_t)n * no);
  float *d_bias = device_alloc<float>(no);
  float *d_grads = device_alloc<float>((size_t)n * no);
  int *d_indices = device_alloc<int>((size_t)n * nf);
  float *d_bin_values = device_alloc<float>(max_candidates);
  int *d_bin_counts = device_alloc<int>(nf);
  int *d_bin_offsets = device_alloc<int>(nf + 1);
  int *d_cand_feature = device_alloc<int>(max_candidates);
  float *d_cand_value = device_alloc<float>(max_candidates);
  float *d_gains = device_alloc<float>(max_scores);
  float *d_sums = oblivious ? nullptr : device_alloc<float>(max_scores * 2 * no);
  int *d_counts = oblivious ? nullptr : device_alloc<int>(max_scores * 2);
  int *d_best_index = device_alloc<int>(max_nodes);
  float *d_best_gain = device_alloc<float>(max_nodes);
  int *d_samples = device_alloc<int>(n), *d_new_samples = device_alloc<int>(n);
  int *d_sample_node = device_alloc<int>(n), *d_new_sample_node = device_alloc<int>(n);
  int *d_node_start = device_alloc<int>(max_nodes), *d_node_count = device_alloc<int>(max_nodes);
  int *d_node_split = device_alloc<int>(max_nodes), *d_node_child = device_alloc<int>(max_nodes);
  int *d_counters = device_alloc<int>(2 * max_nodes);
  int *d_paths = device_alloc<int>((size_t)max_split_nodes * p.max_depth);
  DeviceEnsemble d_tree(1, max_nodes, p.max_depth, no);

  upload(d_obs, obs);
  upload(d_targets, targets);

  std::vector<int> identity(n), bin_counts, bin_offsets(nf + 1), cand_feature, best_index, counters;
  std::vector<float> cand_value, best_gain, first_values;
  std::vector<std::vector<Node>> levels, first_levels;
  for (int i = 0; i < n; i++) identity[i] = i;

  double split_time = 0;
  CHECK(cudaDeviceSynchronize());
  auto train_start = Clock::now();

  // GBRL fit: the initial prediction is the target mean. Treat the whole
  // batch as one leaf and use the same 32-way reduction as the column mean.
  upload(d_samples, identity);
  upload(d_node_start, std::vector<int>{0});
  upload(d_node_count, std::vector<int>{n});
  leaf_value_kernel<<<no, 32>>>(d_targets, d_samples, d_node_start, d_node_count, no, d_bias);
  download(model.bias, d_bias, no);
  init_predictions_kernel<<<n_blocks((size_t)n * no, THREADS_PER_BLOCK), THREADS_PER_BLOCK>>>(d_bias, no, (size_t)n * no, d_preds);

  // The training batch is fixed across boosting iterations.
  auto start = Clock::now();
  transpose_kernel<<<n_blocks((size_t)n * nf, TPB), TPB>>>(d_obs, d_obs_col, n, nf);
  bitonic_sort_kernel<<<nf, TPB>>>(d_obs_col, d_indices, n);
  quantile_kernel<<<nf, p.n_bins, p.n_bins * sizeof(float)>>>(
    d_obs_col, d_indices, n, p.n_bins, d_bin_values, d_bin_counts);
  download(bin_counts, d_bin_counts, nf);
  bin_offsets[0] = 0;
  for (int f = 0; f < nf; f++) bin_offsets[f+1] = bin_offsets[f] + bin_counts[f];
  const int nc = bin_offsets[nf];
  upload(d_bin_offsets, bin_offsets);
  pack_candidates_kernel<<<nf, p.n_bins>>>(
    d_bin_values, d_bin_offsets, p.n_bins, d_cand_feature, d_cand_value);
  download(cand_feature, d_cand_feature, nc);
  download(cand_value, d_cand_value, nc);
  CHECK(cudaGetLastError());
  const double bin_time = elapsed_us(start);

  for (int t = 0; t < p.n_trees; t++) {
    gradient_kernel<<<n_blocks((size_t)n * no, TPB), TPB>>>(d_preds, d_targets, n * no, d_grads);
    upload(d_samples, identity);
    CHECK(cudaMemset(d_sample_node, 0, sizeof(int) * n));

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
      upload(d_node_start, node_start);
      upload(d_node_count, node_count);

      // Oblivious nodes share the entire sequence of splits.
      const int n_best = oblivious ? 1 : nn;
      if (depth > 0) {
        std::vector<int> paths;
        paths.reserve(n_best * depth);
        for (int k = 0; k < n_best; k++)
          paths.insert(paths.end(), nodes[k].path.begin(), nodes[k].path.end());
        upload(d_paths, paths);
      }

      // score all candidates
      CHECK(cudaDeviceSynchronize());
      start = Clock::now();
      const int n_scores = nn * nc;
      if (oblivious) {
        split_reduce_kernel<<<n_scores, reduce_threads, (size_t)reduce_threads * thread_bytes>>>(
          d_obs_col, d_grads, d_samples, d_node_start, d_node_count, d_cand_feature, d_cand_value,
          n, nc, no, MIN_DATA_IN_LEAF, d_gains);
        sum_gains_kernel<<<n_blocks(nc, TPB), TPB>>>(d_gains, nn, nc);
      } else {
        CHECK(cudaMemset(d_sums, 0, sizeof(float) * n_scores * 2 * no));
        CHECK(cudaMemset(d_counts, 0, sizeof(int) * n_scores * 2));
        const size_t blocks = ((size_t)n * nc + TPB - 1) / TPB;
        split_sum_kernel<<<(int)std::min<size_t>(blocks, 1 << 20), TPB>>>(
          d_obs_col, d_grads, d_samples, d_sample_node, d_cand_feature, d_cand_value,
          n, nc, no, d_sums, d_counts);
        split_gain_kernel<<<n_blocks(n_scores, TPB), TPB>>>(
          d_sums, d_counts, n_scores, no, depth, MIN_DATA_IN_LEAF, d_gains);
      }
      best_split_kernel<<<n_best, TPB>>>(d_gains, d_paths, depth, nc, d_best_index, d_best_gain);
      CHECK(cudaGetLastError());
      download(best_index, d_best_index, n_best);
      download(best_gain, d_best_gain, n_best);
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

      upload(d_node_split, node_split);
      upload(d_node_child, node_child);
      CHECK(cudaMemset(d_counters, 0, sizeof(int) * 2 * nn));
      partition_kernel<<<n_blocks(n, TPB), TPB>>>(
        d_obs_col, d_samples, d_sample_node, d_node_start, d_node_count, d_node_split,
        d_node_child, d_cand_feature, d_cand_value, n, d_counters, d_new_samples, d_new_sample_node);
      CHECK(cudaGetLastError());
      std::swap(d_samples, d_new_samples);
      std::swap(d_sample_node, d_new_sample_node);
      download(counters, d_counters, 2 * nn);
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
    upload(d_node_start, leaf_start);
    upload(d_node_count, leaf_count);
    leaf_value_kernel<<<nl * no, TPB>>>(
      d_grads, d_samples, d_node_start, d_node_count, no, d_tree.leaf_values);
    std::vector<float> values;
    download(values, d_tree.leaf_values, (size_t)nl * no);
    model.leaf_values.insert(model.leaf_values.end(), values.begin(), values.end());
    model.first_leaf.push_back(first_leaf);

    // add the new tree to the predictions
    const size_t rows = model.depths.size() - first_row, first_cond = first_row * p.max_depth;
    CHECK(cudaMemcpy(d_tree.depths, &model.depths[first_row], rows * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_tree.features, model.features.data() + first_cond, rows * p.max_depth * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_tree.thresholds, model.thresholds.data() + first_cond, rows * p.max_depth * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_tree.directions, model.directions.data() + first_cond, rows * p.max_depth, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_tree.first_leaf, 0, sizeof(int)));
    predict(d_tree, oblivious, 1, nl, d_obs, n, p, model.lr, d_preds);

    if (validate && t == 0) {
      first_levels = levels;
      first_values = values;
    }
  }
  CHECK(cudaDeviceSynchronize());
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
      download(grads, d_grads, (size_t)n * no);
      ok = check_tree(levels, oblivious, &model.leaf_values[(size_t)model.first_leaf.back() * no],
                      obs, grads, n, nf, no, p.max_depth, MIN_DATA_IN_LEAF, cf, cv);
    }

    download(preds, d_preds, (size_t)n * no);
    ok &= check_predictions(model, 1, model.lr, obs, preds, n, nf, 1000);
    ok &= check_training_error(model, targets, preds);
  }

  device_free(d_obs); device_free(d_obs_col); device_free(d_targets); device_free(d_preds);
  device_free(d_grads); device_free(d_indices); device_free(d_bin_values); device_free(d_bin_counts);
  device_free(d_bin_offsets); device_free(d_cand_feature); device_free(d_cand_value);
  device_free(d_gains); device_free(d_sums); device_free(d_counts);
  device_free(d_best_index); device_free(d_best_gain);
  device_free(d_samples); device_free(d_new_samples); device_free(d_sample_node); device_free(d_new_sample_node);
  device_free(d_node_start); device_free(d_node_count); device_free(d_node_split); device_free(d_node_child);
  device_free(d_counters); device_free(d_paths); device_free(d_bias);
  return ok;
}

// Repeat the trained trees to reach the size of a production ensemble. The
// learning rate is scaled so that the predictions are those of the trained model.
static bool predict_ensemble(const Params& p, bool validate, const Ensemble& model, int ensemble_trees,
                             const std::vector<float>& obs, int n, int repeat)
{
  const int no = p.n_outputs;
  const int copies = (ensemble_trees - 1) / model.n_trees() + 1;
  const size_t trees = (size_t)copies * model.n_trees();
  const size_t leaves = (size_t)copies * model.n_leaves();
  const float lr = model.lr / copies;

  DeviceEnsemble e(trees, leaves, p.max_depth, no);
  const size_t rows = model.depths.size();
  std::vector<int> first_leaf(model.first_leaf);
  for (int c = 0; c < copies; c++) {
    const size_t r = c * rows, conds = rows * p.max_depth;
    CHECK(cudaMemcpy(e.depths + r, model.depths.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e.features + c * conds, model.features.data(), conds * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e.thresholds + c * conds, model.thresholds.data(), conds * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e.directions + c * conds, model.directions.data(), conds, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e.leaf_values + c * model.leaf_values.size(), model.leaf_values.data(),
                     model.leaf_values.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e.first_leaf + (size_t)c * model.n_trees(), first_leaf.data(),
                     first_leaf.size() * sizeof(int), cudaMemcpyHostToDevice));
    for (int& f : first_leaf) f += model.n_leaves();
  }
  float *d_obs = device_alloc<float>(obs.size());
  float *d_preds = device_alloc<float>((size_t)n * no);
  float *d_bias = device_alloc<float>(no);
  upload(d_obs, obs);
  upload(d_bias, model.bias);

  if (validate) repeat = 1;
  CHECK(cudaDeviceSynchronize());
  auto start = Clock::now();
  for (int i = 0; i < repeat; i++) {
    init_predictions_kernel<<<n_blocks((size_t)n * no, THREADS_PER_BLOCK), THREADS_PER_BLOCK>>>(d_bias, no, (size_t)n * no, d_preds);
    predict(e, model.oblivious, (int)trees, (int)leaves, d_obs, n, p, lr, d_preds);
  }
  CHECK(cudaDeviceSynchronize());
  const double time = elapsed_us(start);
  if (!validate)
    printf("Average prediction time (%zu trees, %zu leaves): %f (us)\n", trees, leaves, time / repeat);

  bool ok = true;
  if (validate) {
    std::vector<float> preds;
    download(preds, d_preds, (size_t)n * no);
    ok = check_predictions(model, copies, lr, obs, preds, n, p.n_features, 1000);
  }
  device_free(d_obs);
  device_free(d_preds);
  device_free(d_bias);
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

  if (p.n_samples < 1 || p.n_features < 1 || p.n_outputs < 1 || p.n_bins < 1 ||
      p.n_bins > MAX_THREADS_PER_BLOCK || p.max_depth < 1 || p.max_depth > 12 ||
      p.n_trees < 1 || ensemble_trees < 1 || predict_samples < 1 || repeat < 1) {
    printf("Invalid arguments: all must be positive, bins <= %d and tree depth <= 12\n",
           MAX_THREADS_PER_BLOCK);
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
    ok &= train(p, true, obs, targets, models[i]);
    ok &= predict_ensemble(p, true, models[i], ensemble_trees, predict_obs, predict_samples, 1);
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  if (!ok) return 1;

  for (int i = 0; i < 2; i++) {
    printf("Benchmarking %s trees\n", names[i]);
    Ensemble m = new_model(i);
    train(p, false, obs, targets, m);
    predict_ensemble(p, false, models[i], ensemble_trees, predict_obs, predict_samples, repeat);
  }
  return 0;
}
