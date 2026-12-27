// Serial, double-precision checks of the trees and of the predictions.
// Include kernels.h first (INVALID_GAIN).
#ifndef GBDT_REFERENCE_H
#define GBDT_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Host copy of the trained trees.
// Greedy: conditions are stored per leaf. Oblivious: conditions are stored per tree.
struct Ensemble {
  bool oblivious;
  int max_depth, n_outputs;
  float lr;
  std::vector<int> depths, features, first_leaf;
  std::vector<float> bias, thresholds, leaf_values;
  std::vector<unsigned char> directions;
  int n_trees() const { return (int)first_leaf.size(); }
  int n_leaves() const { return (int)(leaf_values.size() / n_outputs); }
};

// A path stores quantile candidate indices, not just features: another
// threshold of the same feature is still a valid split.
struct Node {
  int start, count, split, child, leaf;
  float gain;
  std::vector<int> path;
  std::vector<unsigned char> path_direction;
};

inline void append_path(Ensemble& model, const Node& node,
                        const std::vector<int>& cf, const std::vector<float>& cv)
{
  const int depth = (int)node.path.size();
  model.depths.push_back(depth);
  for (int l = 0; l < model.max_depth; l++) {
    model.features.push_back(l < depth ? cf[node.path[l]] : 0);
    model.thresholds.push_back(l < depth ? cv[node.path[l]] : 0.f);
    model.directions.push_back(l < depth ? node.path_direction[l] : 0);
  }
}

inline bool check_bias(const std::vector<float>& targets, const std::vector<float>& bias, int n)
{
  for (size_t d = 0; d < bias.size(); d++) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += targets[i * bias.size() + d];
    if (!(std::fabs(sum / n - bias[d]) <= 1e-5 * (1.0 + std::fabs(sum / n)))) {
      printf("Output %zu: bias %f, expected %f\n", d, bias[d], sum / n);
      return false;
    }
  }
  return true;
}

inline bool check_training_error(const Ensemble& model, const std::vector<float>& targets,
                                 const std::vector<float>& preds)
{
  double e0 = 0, e1 = 0;
  for (size_t i = 0; i < targets.size(); i++) {
    // Use the same precision for both residuals. If no split is legal,
    // the fitted model can be identical to the initial bias.
    const double initial = (double)model.bias[i % model.n_outputs] - targets[i];
    const double final_error = (double)preds[i] - targets[i];
    e0 += initial * initial;
    e1 += final_error * final_error;
  }
  printf("Trained %d trees, %d leaves\n", model.n_trees(), model.n_leaves());
  printf("RMSE before and after training: %f %f\n",
         std::sqrt(e0 / targets.size()), std::sqrt(e1 / targets.size()));
  return e1 <= e0;
}

// Quantile thresholds computed with std::sort
inline void reference_candidates(const std::vector<float>& obs, int n, int n_features,
                                 int n_bins, std::vector<int>& cf, std::vector<float>& cv)
{
  std::vector<float> column(n);
  cf.clear(); cv.clear();
  for (int f = 0; f < n_features; f++) {
    for (int i = 0; i < n; i++) column[i] = obs[(size_t)i * n_features + f];
    std::sort(column.begin(), column.end());
    int rank = -1;
    for (int b = 0; b < n_bins; b++) {
      rank += n / (n_bins + 1) + (b < n % (n_bins + 1));
      if (b == 0 || column[rank] != cv.back()) {
        cf.push_back(f);
        cv.push_back(column[rank]);
      }
    }
  }
}

// Gain of all candidates of a node: histogram of the gradients and prefix sums
inline void reference_gains(const std::vector<float>& obs, const std::vector<float>& grads,
                            const std::vector<int>& samples, int n_features, int n_outputs,
                            const std::vector<int>& cf, const std::vector<float>& cv,
                            int min_data_in_leaf, bool oblivious, const Node& node,
                            std::vector<double>& gains, double& parent)
{
  const int nc = (int)cf.size(), no = n_outputs;
  std::vector<double> total(no, 0.0);
  for (int s : samples)
    for (int d = 0; d < no; d++) total[d] += grads[(size_t)s * no + d];
  parent = 0;
  for (int d = 0; d < no; d++) parent += total[d] * total[d];
  parent = samples.empty() ? 0 : std::sqrt(parent / samples.size());

  gains.assign(nc, 0.0);
  for (int first = 0, last; first < nc; first = last) {
    for (last = first; last < nc && cf[last] == cf[first]; last++);
    const int bins = last - first;
    std::vector<double> hist((size_t)(bins + 1) * no, 0.0), left(no, 0.0);
    std::vector<int> cnt(bins + 1, 0);
    for (int s : samples) {
      const float x = obs[(size_t)s * n_features + cf[first]];
      // the first threshold that is not less than x: the sample goes left from there on
      const int b = std::lower_bound(cv.begin() + first, cv.begin() + last, x) - (cv.begin() + first);
      cnt[b]++;
      for (int d = 0; d < no; d++) hist[(size_t)b * no + d] += grads[(size_t)s * no + d];
    }
    int nl = 0;
    for (int b = 0; b < bins; b++) {
      nl += cnt[b];
      const int nr = (int)samples.size() - nl;
      double l = 0, r = 0;
      for (int d = 0; d < no; d++) {
        left[d] += hist[(size_t)b * no + d];
        l += left[d] * left[d];
        r += (total[d] - left[d]) * (total[d] - left[d]);
      }
      const double score = std::sqrt((nl ? l / nl : 0) + (nr ? r / nr : 0));
      if (nl < min_data_in_leaf || nr < min_data_in_leaf || (!oblivious && score == 0))
        gains[first + b] = INVALID_GAIN;
      else
        gains[first + b] = score - (oblivious || node.path.empty() ? 0 : parent);
    }
  }
  for (int c : node.path) gains[c] = INVALID_GAIN;
}

// Follow the splits of a tree and check that each one is optimal, that its
// reported gain is right, and that the leaf values are the mean gradients.
inline bool check_tree(const std::vector<std::vector<Node>>& levels, bool oblivious,
                       const float* leaf_values, const std::vector<float>& obs,
                       const std::vector<float>& grads, int n, int n_features, int n_outputs,
                       int max_depth, int min_data_in_leaf,
                       const std::vector<int>& cf, const std::vector<float>& cv)
{
  std::vector<std::vector<int>> samples(1), next;
  for (int i = 0; i < n; i++) samples[0].push_back(i);
  std::vector<double> gains, sum;
  bool ok = true;

  for (size_t level = 0; level < levels.size(); level++) {
    const std::vector<Node>& nodes = levels[level];
    next.assign(level + 1 < levels.size() ? levels[level+1].size() : 0, std::vector<int>());
    sum.assign(cf.size(), 0.0);
    double scale = 0;

    for (size_t k = 0; k < nodes.size(); k++) {
      const Node& node = nodes[k];
      if (node.count != (int)samples[k].size()) {
        printf("Level %zu node %zu: sample count mismatch\n", level, k);
        return false;
      }
      if ((int)level < max_depth) {
        double parent;
        reference_gains(obs, grads, samples[k], n_features, n_outputs, cf, cv,
                        min_data_in_leaf, oblivious, node, gains, parent);
        scale += parent;
        for (size_t c = 0; c < cf.size(); c++) sum[c] += gains[c];

        // greedy trees: per node; oblivious trees: once all nodes are added
        if (!oblivious || k + 1 == nodes.size()) {
          const std::vector<double>& g = oblivious ? sum : gains;
          const double best = *std::max_element(g.begin(), g.end());
          const double tol = 1e-4 * ((oblivious ? scale : parent) + 1.0);
          // A missing split is not equivalent to a valid zero-gain split:
          // GBRL still creates both children in the latter case.
          if (node.split < 0 && best == 0.0) {
            printf("Level %zu node %zu: skipped a valid zero-gain split\n", level, k);
            ok = false;
          }
          double chosen = 0;
          if (node.split >= 0) {
            chosen = g[node.split];
            if (chosen <= INVALID_GAIN || !(std::fabs(chosen - node.gain) <= tol)) {
              printf("Level %zu node %zu: gain %f, expected %f\n", level, k, node.gain, chosen);
              ok = false;
            }
          }
          if (!(best - chosen <= tol)) {
            printf("Level %zu node %zu: gain of the split %f, best %f\n", level, k, chosen, best);
            ok = false;
          }
        }
      }
      if (node.split >= 0) {
        for (int s : samples[k])
          next[node.child + (obs[(size_t)s * n_features + cf[node.split]] > cv[node.split])].push_back(s);
      } else {
        for (int d = 0; d < n_outputs; d++) {
          double mean = 0;
          for (int s : samples[k]) mean += grads[(size_t)s * n_outputs + d];
          if (!samples[k].empty()) mean /= samples[k].size();
          const double value = leaf_values[(size_t)node.leaf * n_outputs + d];
          if (!(std::fabs(mean - value) <= 1e-4 * (1.0 + std::fabs(mean)))) {
            printf("Leaf %d output %d: value %f, expected %f\n", node.leaf, d, value, mean);
            ok = false;
          }
        }
      }
    }
    samples.swap(next);
  }
  return ok;
}

// Traverse all trees for some of the samples
inline bool check_predictions(const Ensemble& e, int copies, float lr,
                              const std::vector<float>& obs, const std::vector<float>& preds,
                              int n, int n_features, int n_checks)
{
  const int no = e.n_outputs;
  std::vector<double> ref(no);
  for (int k = 0; k < std::min(n, n_checks); k++) {
    const int s = (int)((size_t)k * n / std::min(n, n_checks));
    const float* x = &obs[(size_t)s * n_features];
    std::copy(e.bias.begin(), e.bias.end(), ref.begin());
    for (int t = 0; t < e.n_trees(); t++) {
      int leaf = -1;
      if (e.oblivious) {
        leaf = 0;
        for (int l = 0; l < e.depths[t]; l++)
          leaf = 2 * leaf + (x[e.features[(size_t)t * e.max_depth + l]] > e.thresholds[(size_t)t * e.max_depth + l]);
        leaf += e.first_leaf[t];
      } else {
        const int end = t + 1 < e.n_trees() ? e.first_leaf[t+1] : e.n_leaves();
        for (int i = e.first_leaf[t]; i < end && leaf < 0; i++) {
          bool in = true;
          for (int l = 0; l < e.depths[i] && in; l++) {
            const size_t c = (size_t)i * e.max_depth + l;
            in = (x[e.features[c]] > e.thresholds[c]) == (e.directions[c] != 0);
          }
          if (in) leaf = i;
        }
      }
      for (int d = 0; d < no; d++)
        ref[d] -= (double)lr * copies * e.leaf_values[(size_t)leaf * no + d];
    }
    for (int d = 0; d < no; d++) {
      const double p = preds[(size_t)s * no + d];
      if (!(std::fabs(p - ref[d]) <= 2e-3 * (1.0 + std::fabs(ref[d])))) {
        printf("Sample %d output %d: prediction %f, expected %f\n", s, d, p, ref[d]);
        return false;
      }
    }
  }
  return true;
}

#endif
