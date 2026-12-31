#ifndef REFERENCE_H
#define REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Sequential version of the inference with compression at inference time.
// Weights and biases are read from the files, and stored as dense matrices.
class SNICIT_Reference {
  int n, layers, threshold, seeds, classes;
  bool is_cifar;
  std::vector<float> in_w, in_b, out_w, out_b;
  std::vector<std::vector<float>> w, b;
  std::vector<int> centroid; // of each row; -1: the row is a centroid
  std::vector<char> uncertain; // rows whose result depends on rounding
  std::vector<char> maybe_centroid; // rows that rounding may turn into a centroid

  typedef std::vector<float> Matrix;

  static std::vector<float> read(const std::string& name) {
    std::vector<float> v;
    std::ifstream file(name);
    std::string line;
    while (std::getline(file, line)) v.push_back(std::stof(line));
    return v;
  }

  static float clamp(float x) { return std::min(1.f, std::max(0.f, x)); }

  // y (1 x rows) * weight (rows x cols)
  static void multiply(const float* y, const float* weight, int rows, int cols, float* z) {
    for (int j = 0; j < rows; j++) {
      if (y[j] == 0) continue;
      for (int k = 0; k < cols; k++) z[k] += y[j] * weight[j * cols + k];
    }
  }

  static Matrix forward(const float* y, int batch, const Matrix& weight,
                        const Matrix& bias, int rows, int cols, bool activation) {
    Matrix z((size_t)batch * cols);
    for (int i = 0; i < batch; i++) {
      float* row = &z[(size_t)i * cols];
      std::copy(bias.begin(), bias.begin() + cols, row);
      multiply(y + (size_t)i * rows, weight.data(), rows, cols, row);
      if (activation)
        for (int k = 0; k < cols; k++) row[k] = clamp(row[k]);
    }
    return z;
  }

  // The rounding error of the activations, which are in [0, 1], is about 1e-6.
  // When a difference is this close to a threshold, the device may take the
  // other decision.
  static constexpr float margin = 2e-6f;

  // set small differences to zero
  float cutoff(float d, float tolerance, int row) {
    if (std::fabs(std::fabs(d) - tolerance) < margin) uncertain[row] = 1;
    return std::fabs(d) > tolerance ? d : 0;
  }

  // number of elements that differ by more than a tolerance, and the lowest and
  // highest numbers that the device may count
  struct Distance { int count, low, high; };

  Distance distance(const float* a, const float* b, float tolerance) const {
    Distance d = {0, 0, 0};
    for (int k = 0; k < n; k++) {
      float diff = std::fabs(a[k] - b[k]);
      d.count += diff > tolerance;
      d.low += diff > tolerance + margin;
      d.high += diff > tolerance - margin;
    }
    return d;
  }

public:
  SNICIT_Reference(const std::string& weight_path, const std::string& bias_path,
                   int neurons, int num_layers, int layer_threshold, int seed_size,
                   int num_classes, int batch, bool cifar)
    : n(neurons), layers(num_layers), threshold(layer_threshold), seeds(seed_size),
      classes(num_classes), is_cifar(cifar), centroid(batch, 0),
      uncertain(batch, 0), maybe_centroid(batch, 0)
  {
    int offset = is_cifar ? 1 : 2;
    if (!is_cifar) {
      in_w = read(weight_path + "l1-dense.tsv");
      in_b = read(bias_path + "l1-dense.tsv");
    }
    for (int l = 0; l < layers; l++) {
      std::string name = "l" + std::to_string(l + offset) + "-sparse.tsv";
      Matrix dense((size_t)n * n);
      std::ifstream file(weight_path + name);
      int row, col;
      float value;
      while (file >> row >> col >> value) dense[row * n + col] += value;
      w.push_back(dense);
      b.push_back(read(bias_path + name));
    }
    std::string name = "l" + std::to_string(layers + offset) + "-dense.tsv";
    out_w = read(weight_path + name);
    out_b = read(bias_path + name);
  }

  bool is_uncertain(int row) const { return uncertain[row]; }

  Matrix infer(const float* input, int input_size, int batch) {
    Matrix y = is_cifar ? Matrix(input, input + (size_t)batch * n)
                        : forward(input, batch, in_w, in_b, input_size, n, true);

    for (int l = 0; l < threshold; l++)
      y = forward(y.data(), batch, w[l], b[l], n, n, true);

    // select the centroids from evenly spaced rows: a candidate that is close
    // to an earlier one is removed. 'possible' and 'certain' are the candidates
    // that the device may keep and those that it keeps whatever the rounding.
    std::vector<int> candidates;
    for (int i = 0; i < seeds; i++) candidates.push_back(i * batch / seeds);
    std::vector<char> kept(seeds, 1), possible(seeds, 1), certain(seeds, 1);
    for (int i = 0; i < seeds; i++) {
      if (!possible[i]) continue;
      const bool i_kept = kept[i], i_certain = certain[i];
      for (int j = 0; j < seeds; j++) {
        if (j == i || !possible[j]) continue;
        Distance d = distance(&y[(size_t)candidates[j] * n], &y[(size_t)candidates[i] * n], 0.03f);
        if (i_kept && d.count < n * 0.03f) kept[j] = 0;
        if (d.low < n * 0.03f) certain[j] = 0;
        if (i_certain && d.high < n * 0.03f) possible[j] = 0;
      }
    }
    for (int i = 0; i < seeds; i++) {
      if (kept[i]) centroid[candidates[i]] = -1;
      if (possible[i] && !certain[i]) maybe_centroid[candidates[i]] = 1;
    }
    // the device does not reset the centroids between the batches
    uncertain = maybe_centroid;

    // the other rows are replaced with the difference from the nearest centroid
    std::vector<char> active(batch, 1);
    Matrix delta = y;
    std::vector<Distance> dist(seeds);
    for (int i = 0; i < batch; i++) {
      if (centroid[i] == -1) continue;
      int nearest = -1;
      for (int c = 0; c < seeds; c++) {
        if (!possible[c]) continue;
        dist[c] = distance(&y[(size_t)candidates[c] * n], &y[(size_t)i * n], 0.04f);
        if (kept[c] && (nearest == -1 || dist[c].count < dist[nearest].count)) nearest = c;
      }
      centroid[i] = candidates[nearest];
      // may the device select another centroid ? The first one wins a tie.
      if (!certain[nearest]) uncertain[i] = 1;
      for (int c = 0; c < seeds; c++)
        if (possible[c] && c != nearest &&
            dist[c].low < dist[nearest].high + (c < nearest)) uncertain[i] = 1;
      active[i] = 0;
      for (int k = 0; k < n; k++) {
        delta[i * n + k] = cutoff(y[i * n + k] - y[centroid[i] * n + k], 0.04f, i);
        if (delta[i * n + k] != 0) active[i] = 1;
      }
    }

    // the remaining layers are applied to the rows with a nonzero difference
    for (int l = threshold; l < layers; l++) {
      Matrix z((size_t)batch * n);
      for (int i = 0; i < batch; i++)
        if (active[i]) multiply(&delta[(size_t)i * n], w[l].data(), n, n, &z[(size_t)i * n]);

      for (int i = 0; i < batch; i++) {
        if (!active[i]) continue;
        active[i] = centroid[i] == -1;
        for (int k = 0; k < n; k++) {
          float v = z[i * n + k];
          if (centroid[i] == -1) {
            delta[i * n + k] = clamp(v + b[l][k]);
          } else {
            float base = z[centroid[i] * n + k] + b[l][k];
            delta[i * n + k] = cutoff(clamp(base + v) - clamp(base), 0.05f, i);
            if (delta[i * n + k] != 0) active[i] = 1;
          }
        }
      }
    }

    y = delta;
    for (int i = 0; i < batch; i++)
      if (centroid[i] != -1)
        for (int k = 0; k < n; k++) y[i * n + k] += delta[centroid[i] * n + k];

    return forward(y.data(), batch, out_w, out_b, n, classes, false);
  }
};

// output: num_input x classes values of the output layer on the device
// correct: number of correct predictions counted on the device
inline bool verify(SNICIT_Reference& reference, const float* input, int input_size,
                   const float* output, const int* label, int correct,
                   int num_input, int batch_size, int classes)
{
  float max_error = 0;
  int bad_rows = 0, uncertain_rows = 0, expected_correct = 0;
  int num_rows = num_input / batch_size * batch_size;

  for (int start = 0; start < num_rows; start += batch_size) {
    std::vector<float> expected =
      reference.infer(input + (size_t)start * input_size, input_size, batch_size);

    for (int i = 0; i < batch_size; i++) {
      const float* e = &expected[(size_t)i * classes];
      const float* o = output + (size_t)(start + i) * classes;
      float error = 0;
      bool finite = true;
      for (int k = 0; k < classes; k++) {
        // test the exponent as a compiler may assume there is no NaN
        unsigned int bits;
        memcpy(&bits, &o[k], sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) finite = false;
        else error = std::max(error, std::fabs(o[k] - e[k]));
      }
      if (std::max_element(o, o + classes) - o == label[start + i]) expected_correct++;

      if (finite && reference.is_uncertain(i)) {
        uncertain_rows++;
        continue;
      }
      max_error = std::max(max_error, error);
      if (!finite || error > 1e-3f) bad_rows++;
    }
  }

  std::cout << "Maximum error of the outputs: " << max_error << ", inputs with an error above 1e-3: "
            << bad_rows << " of " << num_rows << " (" << uncertain_rows
            << " not compared as they depend on rounding)" << std::endl;
  std::cout << "Correct predictions: " << correct << ", expected " << expected_correct << std::endl;
  // the comparison is meaningless when few inputs are left
  return bad_rows == 0 && uncertain_rows <= num_rows / 10 && correct == expected_correct;
}

#endif
