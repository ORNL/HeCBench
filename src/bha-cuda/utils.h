// Host-side problem generation and Hessian structure shared by the CUDA, HIP and SYCL versions.
//
// Within a block row, the columns of each block pair are contiguous at the same row-relative
// offset (the write offset) for every row of the block, in scalar CSR or in uniform block (BSR)
// storage.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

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

// A residual batch: factors of one type, each touching `num_blocks` states.
struct ResidualBatch {
  const char *name;
  int num_factors = 0, residual_dim = 0, tangent_dim = 0, num_blocks = 0;
  std::vector<int> slot_sizes;  // per slot: tangent size of its state
  std::vector<int> states;      // per factor and slot: the state
  std::vector<float> jacobians; // per factor: residual_dim x tangent_dim, row-major
  std::vector<float> residuals; // per factor: residual_dim
};

struct FactorGraph {
  std::vector<int> state_size;  // per state: tangent size
  std::vector<int> state_col;   // per state: first global column, -1 for a constant state
  int num_cols = 0;
  std::vector<ResidualBatch> batches;
};

// Bundle adjustment of a trajectory: `poses` SE(3) states (6) linked by odometry (i, i + 1)
// and loop closures (i, i + 5), 6 residuals each, and `landmarks` points (3), each observed
// by `observations` consecutive poses, 2 residuals each. Pose 0 is constant (the gauge).
inline FactorGraph MakeBundleAdjustment(int poses, int landmarks, int observations,
                                        uint64_t seed) {
  FactorGraph g;
  g.state_size.assign(poses, 6);
  g.state_size.resize(poses + landmarks, 3);
  g.state_col.assign(poses + landmarks, -1);
  for (int s = 1; s < poses + landmarks; ++s) {
    g.state_col[s] = g.num_cols;
    g.num_cols += g.state_size[s];
  }
  Lcg rng(seed);
  auto fill = [&](ResidualBatch &b) {
    b.tangent_dim = 0;
    for (int size : b.slot_sizes) b.tangent_dim += size;
    b.num_blocks = static_cast<int>(b.slot_sizes.size());
    b.num_factors = static_cast<int>(b.states.size()) / b.num_blocks;
    b.jacobians.resize(static_cast<size_t>(b.num_factors) * b.residual_dim * b.tangent_dim);
    b.residuals.resize(static_cast<size_t>(b.num_factors) * b.residual_dim);
    for (auto &v : b.jacobians) v = rng.Uniform();
    for (auto &v : b.residuals) v = rng.Uniform();
  };
  ResidualBatch between;
  between.name = "between";
  between.residual_dim = 6;
  between.slot_sizes = {6, 6};
  for (int i = 0; i < poses; ++i) {
    for (int d : {1, 5}) {
      if (i + d >= poses) continue;
      between.states.push_back(i);
      between.states.push_back(i + d);
    }
  }
  fill(between);
  ResidualBatch projection;
  projection.name = "projection";
  projection.residual_dim = 2;
  projection.slot_sizes = {6, 3};
  for (int l = 0; l < landmarks; ++l) {
    const int first = static_cast<int>(static_cast<int64_t>(l) * poses / landmarks);
    for (int k = 0; k < observations; ++k) {
      projection.states.push_back((first + k) % poses);
      projection.states.push_back(poses + l);
    }
  }
  fill(projection);
  g.batches.push_back(std::move(between));
  g.batches.push_back(std::move(projection));
  return g;
}

// The Hessian pattern in units of `unit` x `unit` tiles (1: scalar CSR) and the scatter maps.
struct HessianPattern {
  int unit = 1;
  std::vector<int> row_offsets, col_ids;   // per unit row: unit columns, ascending
  size_t num_values = 0;                   // floats of the value array
  std::vector<std::vector<int>> factor_cols;    // per batch: per factor and slot, the column
  std::vector<std::vector<int>> write_offsets;  // per batch: per factor, nb x nb run offsets
};

inline HessianPattern BuildPattern(const FactorGraph &g, int unit) {
  const int num_states = static_cast<int>(g.state_size.size());
  // Per free state: the free states it shares a factor with (itself included).
  std::vector<std::vector<int>> nbr(num_states);
  for (int s = 0; s < num_states; ++s) {
    if (g.state_col[s] >= 0) nbr[s].push_back(s);
  }
  for (const auto &b : g.batches) {
    for (int f = 0; f < b.num_factors; ++f) {
      const int *st = b.states.data() + static_cast<size_t>(f) * b.num_blocks;
      for (int x = 0; x < b.num_blocks; ++x) {
        for (int y = 0; y < b.num_blocks; ++y) {
          if (x != y && g.state_col[st[x]] >= 0 && g.state_col[st[y]] >= 0) {
            nbr[st[x]].push_back(st[y]);
          }
        }
      }
    }
  }
  for (auto &v : nbr) {
    std::sort(v.begin(), v.end(), [&](int x, int y) { return g.state_col[x] < g.state_col[y]; });
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }
  HessianPattern h;
  h.unit = unit;
  h.row_offsets.assign(g.num_cols / unit + 1, 0);
  for (int s = 0; s < num_states; ++s) {
    if (g.state_col[s] < 0) continue;
    for (int r = 0; r < g.state_size[s] / unit; ++r) {
      for (int t : nbr[s]) {
        for (int k = 0; k < g.state_size[t] / unit; ++k) {
          h.col_ids.push_back(g.state_col[t] / unit + k);
        }
      }
      h.row_offsets[g.state_col[s] / unit + r + 1] = static_cast<int>(h.col_ids.size());
    }
  }
  h.num_values = h.col_ids.size() * unit * unit;
  // The row-relative offset of the run of state t in the rows of state s.
  auto run_offset = [&](int s, int t) {
    int offset = 0;
    for (int u : nbr[s]) {
      if (u == t) return offset;
      offset += g.state_size[u] / unit;
    }
    return -1;
  };
  for (const auto &b : g.batches) {
    std::vector<int> cols(static_cast<size_t>(b.num_factors) * b.num_blocks);
    std::vector<int> offsets(static_cast<size_t>(b.num_factors) * b.num_blocks * b.num_blocks, 0);
    for (int f = 0; f < b.num_factors; ++f) {
      const int *st = b.states.data() + static_cast<size_t>(f) * b.num_blocks;
      for (int x = 0; x < b.num_blocks; ++x) {
        cols[static_cast<size_t>(f) * b.num_blocks + x] = g.state_col[st[x]];
        for (int y = 0; y < b.num_blocks; ++y) {
          if (g.state_col[st[x]] >= 0 && g.state_col[st[y]] >= 0) {
            offsets[(static_cast<size_t>(f) * b.num_blocks + x) * b.num_blocks + y] =
                run_offset(st[x], st[y]);
          }
        }
      }
    }
    h.factor_cols.push_back(std::move(cols));
    h.write_offsets.push_back(std::move(offsets));
  }
  return h;
}

// The per-batch column tables of BlockHessianAssembler::BuildPlans().
struct BatchTables {
  std::vector<int> block_of_col, offset_in_block, tile_of_col, sub_of_col, triangular_pairs;
};

inline BatchTables BuildTables(const ResidualBatch &b, int block_size) {
  BatchTables t;
  for (int s = 0; s < b.num_blocks; ++s) {
    for (int k = 0; k < b.slot_sizes[s]; ++k) {
      t.block_of_col.push_back(s);
      t.offset_in_block.push_back(k);
    }
  }
  for (int p = 0; p < b.tangent_dim; ++p) {
    for (int q = p; q < b.tangent_dim; ++q) t.triangular_pairs.push_back((p << 16) | q);
  }
  t.tile_of_col.assign(b.tangent_dim, 0);
  t.sub_of_col.assign(b.tangent_dim, 0);
  if (block_size > 1) {
    for (int p = 0; p < b.tangent_dim; ++p) {
      t.tile_of_col[p] = t.offset_in_block[p] / block_size;
      t.sub_of_col[p] = t.offset_in_block[p] % block_size;
    }
  }
  return t;
}

// The warps per block that fit the per-warp staging arena in `max_shared_bytes`, at most
// `max_warps` (PickWarpsPerBlock of the assembler); 0 if not even one fits.
inline int PickWarpsPerBlock(int residual_dim, int tangent_dim, int num_blocks, int max_warps,
                             size_t max_shared_bytes, size_t &shared_bytes) {
  const size_t block_ints = static_cast<size_t>(4) * tangent_dim +
                            static_cast<size_t>(tangent_dim) * (tangent_dim + 1) / 2;
  const size_t warp_ints = static_cast<size_t>(residual_dim) * tangent_dim + residual_dim +
                           2 * static_cast<size_t>(tangent_dim) + num_blocks * num_blocks;
  const size_t warp_bytes = warp_ints * sizeof(int);
  const size_t block_bytes = block_ints * sizeof(int);
  int warps = max_warps;
  if (warp_bytes > 0) {
    size_t budget =
        max_shared_bytes > block_bytes ? (max_shared_bytes - block_bytes) / warp_bytes : 0;
    warps = static_cast<int>(std::min<size_t>(warps, budget));
  }
  shared_bytes = block_bytes + static_cast<size_t>(std::max(warps, 0)) * warp_bytes;
  return std::max(warps, 0);
}

inline void PrintProblem(const FactorGraph &g, const HessianPattern &csr,
                         const HessianPattern &bsr) {
  printf("States: %zu, free columns: %d\n", g.state_size.size(), g.num_cols);
  for (const auto &b : g.batches) {
    printf("  batch %-10s %8d factors, residual %d, tangent %d, %d states each\n", b.name,
           b.num_factors, b.residual_dim, b.tangent_dim, b.num_blocks);
  }
  printf("Hessian: CSR %zu values, BSR %dx%d %zu tiles\n", csr.num_values, bsr.unit, bsr.unit,
         bsr.col_ids.size());
}
