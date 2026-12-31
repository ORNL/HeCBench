// Host-side problem generation and symbolic setup shared by the CUDA, HIP and SYCL versions.
//
// The setup follows the solver's Initialize(): the supervariable graph
// (SupervariableKernel, AdjacencyKernel), the symbolic analysis (AnalyzeCholesky), where each
// nonzero of A lands in the factor (AssemblyMapKernel), the diagonal slots (DiagonalSlotKernel)
// and the relative map of the updates (RelmapKernel), computed here on the host.

#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

#include "block_sparse_cholesky_analysis.h"

using cunls::internal::CholeskyPlan;

// A deterministic generator, so every version builds the same problem.
struct Lcg {
  uint64_t state;
  explicit Lcg(uint64_t seed) : state(seed) {}
  uint32_t Next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(state >> 33);
  }
  // Uniform in [-1, 1).
  float Uniform() { return static_cast<float>(Next() & 0xFFFFFF) / 8388608.0f - 1.0f; }
};

// A sparse SPD system A x = b; A in CSR with both triangles stored.
struct SparseSystem {
  int n = 0;
  std::vector<int> row_offsets, col_ids;
  std::vector<float> values;
  std::vector<float> rhs;
};

// The normal equations of `batch` independent pose graphs, each on an nx x ny grid with states
// of `block` components: a factor between each node and its right, lower and lower-right
// neighbors with random Jacobian blocks (H += [Ju Jv]^T [Ju Jv]), plus a prior `lambda` I on
// every state. Many small graphs make many small panels (the warp kernels), one large graph
// wide panels (the CTA kernels).
inline SparseSystem MakeGridSystem(int nx, int ny, int block, int batch, uint64_t seed) {
  const int grid = nx * ny, nodes = grid * batch, b = block, bb = b * b;
  const float lambda = 1.0f;
  // Per node: its neighbors (itself included), ascending, and their b x b blocks (row-major).
  std::vector<std::vector<int>> nbr(nodes);
  for (int u = 0; u < nodes; ++u) {
    const int g = u / grid, x = u % grid % nx, y = u % grid / nx;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        // The edges of the triangulated grid: right/left, down/up, and one diagonal.
        if ((dx == 1 && dy == -1) || (dx == -1 && dy == 1)) continue;
        const int xx = x + dx, yy = y + dy;
        if (xx < 0 || xx >= nx || yy < 0 || yy >= ny) continue;
        nbr[u].push_back(g * grid + yy * nx + xx);
      }
    }
  }
  std::vector<std::vector<float>> blk(nodes);
  for (int u = 0; u < nodes; ++u) blk[u].assign(nbr[u].size() * bb, 0.f);
  auto slot = [&](int u, int v) {
    int k = 0;
    while (nbr[u][k] != v) ++k;
    return blk[u].data() + k * bb;
  };
  Lcg rng(seed);
  std::vector<float> ju(bb), jv(bb);
  for (int u = 0; u < nodes; ++u) {
    float *huu = slot(u, u);
    for (int i = 0; i < b; ++i) huu[i * b + i] += lambda;
    const int g = u / grid, x = u % grid % nx, y = u % grid / nx;
    const int cand[3][2] = {{x + 1, y}, {x, y + 1}, {x + 1, y + 1}};
    for (const auto &c : cand) {
      if (c[0] >= nx || c[1] >= ny) continue;
      const int v = g * grid + c[1] * nx + c[0];
      for (int i = 0; i < bb; ++i) ju[i] = rng.Uniform();
      for (int i = 0; i < bb; ++i) jv[i] = rng.Uniform();
      float *h_uu = slot(u, u), *h_uv = slot(u, v), *h_vu = slot(v, u), *h_vv = slot(v, v);
      // J rows r, columns i: H(i, j) = sum_r J(r, i) J(r, j).
      for (int i = 0; i < b; ++i) {
        for (int j = 0; j < b; ++j) {
          float uu = 0.f, uv = 0.f, vv = 0.f;
          for (int r = 0; r < b; ++r) {
            uu += ju[r * b + i] * ju[r * b + j];
            uv += ju[r * b + i] * jv[r * b + j];
            vv += jv[r * b + i] * jv[r * b + j];
          }
          h_uu[i * b + j] += uu;
          h_uv[i * b + j] += uv;
          h_vu[j * b + i] += uv;
          h_vv[i * b + j] += vv;
        }
      }
    }
  }
  SparseSystem s;
  s.n = nodes * b;
  s.row_offsets.assign(s.n + 1, 0);
  for (int u = 0; u < nodes; ++u) {
    for (int i = 0; i < b; ++i) {
      const int row = u * b + i;
      for (size_t k = 0; k < nbr[u].size(); ++k) {
        for (int j = 0; j < b; ++j) {
          s.col_ids.push_back(nbr[u][k] * b + j);
          s.values.push_back(blk[u][k * bb + i * b + j]);
        }
      }
      s.row_offsets[row + 1] = static_cast<int>(s.col_ids.size());
    }
  }
  s.rhs.resize(s.n);
  for (int i = 0; i < s.n; ++i) s.rhs[i] = rng.Uniform();
  return s;
}

// Position of permuted row `row` (at or after the panel's first column) in a panel
// (PanelRowPosition of the solver).
inline int HostPanelRowPosition(const CholeskyPlan::Panel &panel, const int *below_rows, int row) {
  if (row < panel.col + panel.width) return row - panel.col;
  const int *rows = below_rows + panel.rows_offset;
  int lo = 0, hi = panel.height - panel.width;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (rows[mid] < row) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return panel.width + lo;
}

// Everything the numeric phase needs besides the plan.
struct Setup {
  CholeskyPlan plan;
  std::vector<float> factor;          // A scattered into the panels of L (the solver's assembly)
  std::vector<int64_t> diagonal_slot; // empty when every panel is a leaf
  std::vector<int> relmap;
};

inline Setup Analyze(const SparseSystem &a) {
  const int n = a.n;
  const int *ro = a.row_offsets.data(), *ci = a.col_ids.data();
  // Supervariables: consecutive rows with identical patterns.
  std::vector<int> start{0}, supervariable(n);
  for (int i = 0; i < n; ++i) {
    bool differs = i == 0;
    if (i > 0) {
      const int p = ro[i - 1], b = ro[i], c = ro[i + 1];
      if (c - b != b - p) {
        differs = true;
      } else {
        for (int k = 0; k < b - p && !differs; ++k) differs = ci[p + k] != ci[b + k];
      }
    }
    if (i > 0 && differs) start.push_back(i);
    supervariable[i] = static_cast<int>(start.size()) - 1;
  }
  const int nb = static_cast<int>(start.size());
  start.push_back(n);
  // Their graph, from the pattern of each supervariable's first row.
  std::vector<int> adjacency_offsets{0}, adjacency;
  for (int v = 0; v < nb; ++v) {
    const int r = start[v];
    for (int e = ro[r]; e < ro[r + 1]; ++e) {
      const int u = supervariable[ci[e]];
      if (u != v && (e == ro[r] || u != supervariable[ci[e - 1]])) adjacency.push_back(u);
    }
    adjacency_offsets.push_back(static_cast<int>(adjacency.size()));
  }

  Setup s;
  s.plan = cunls::internal::AnalyzeCholesky(n, start, adjacency_offsets, adjacency);
  const CholeskyPlan &plan = s.plan;
  const size_t np = plan.panels.size();
  std::vector<int> iperm(n), col_panel(n);
  for (int c = 0; c < n; ++c) iperm[plan.perm[c]] = c;
  for (size_t p = 0; p < np; ++p) {
    const auto &panel = plan.panels[p];
    for (int c = panel.col; c < panel.col + panel.width; ++c) col_panel[c] = static_cast<int>(p);
  }

  // The assembled factor: the lower triangle of the permuted A in the panels.
  s.factor.assign(plan.factor_size, 0.f);
  std::vector<int64_t> diagonal_dst(n, -1);  // per permuted column: where A's diagonal lands
  for (int i = 0; i < n; ++i) {
    const int ip = iperm[i];
    for (int e = ro[i]; e < ro[i + 1]; ++e) {
      const int jp = iperm[ci[e]];
      if (ip < jp) continue;
      const auto &panel = plan.panels[col_panel[jp]];
      const int64_t d = panel.offset + static_cast<int64_t>(jp - panel.col) * panel.height +
                        HostPanelRowPosition(panel, plan.below_rows.data(), ip);
      s.factor[d] = a.values[e];
      if (ip == jp) diagonal_dst[ip] = d;
    }
  }
  bool updated = false;
  for (const auto &panel : plan.panels) updated = updated || !panel.leaf;
  if (updated) {
    s.diagonal_slot.resize(n);
    for (int i = 0; i < n; ++i) {
      s.diagonal_slot[i] = !plan.panels[col_panel[i]].leaf ? diagonal_dst[i] : -1;
    }
  }

  // The relative map: per run, the target positions of the source's below rows from the run on.
  s.relmap.assign(plan.relmap_size, 0);
  for (const auto &run : plan.runs) {
    const auto &source = plan.panels[run.source], &target = plan.panels[run.target];
    const int *rows = plan.below_rows.data() + source.rows_offset;
    const int count = source.height - source.width;
    for (int i = run.begin; i < count; ++i) {
      s.relmap[run.relmap_offset + i - run.begin] =
          HostPanelRowPosition(target, plan.below_rows.data(), rows[i]);
    }
  }
  return s;
}

inline void PrintPlan(const SparseSystem &a, const CholeskyPlan &plan) {
  printf("Matrix: n = %d, nnz = %zu\n", a.n, a.col_ids.size());
  printf("Plan: %d supervariables, %s ordering, %d supernodes, %zu panels (%d small), "
         "%d levels, %zu launches, factor %.2f M entries, %.3f GFLOP\n",
         plan.num_supervariables, plan.ordering, plan.num_supernodes, plan.panels.size(),
         plan.num_small_panels, plan.num_levels, plan.program.size(), plan.factor_size / 1e6,
         plan.flops / 1e9);
  // Launches and tasks per kernel: [phase][CTA, warp 8, warp 16, warp 32].
  long launches[3][4] = {}, tasks[3][4] = {};
  for (const auto &l : plan.program) {
    const int ph = static_cast<int>(l.phase);
    const int w = l.warp_width == 0 ? 0 : l.warp_width == 8 ? 1 : l.warp_width == 16 ? 2 : 3;
    launches[ph][w]++;
    tasks[ph][w] += l.num_tasks;
  }
  const char *phase[3] = {"Factor", "Update", "Backward"};
  const char *kind[4] = {"Kernel", "KernelByWarp<8>", "KernelByWarp<16>", "KernelByWarp<32>"};
  for (int ph = 0; ph < 3; ++ph) {
    for (int w = 0; w < 4; ++w) {
      if (launches[ph][w] == 0) continue;
      char name[64];
      snprintf(name, sizeof(name), "%s%s", phase[ph], kind[w]);
      printf("  %-26s %6ld launches %9ld tasks\n", name, launches[ph][w], tasks[ph][w]);
    }
  }
}
