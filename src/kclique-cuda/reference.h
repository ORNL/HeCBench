#ifndef KCLIQUE_REFERENCE_H
#define KCLIQUE_REFERENCE_H

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <random>
#include <utility>
#include <vector>

// Directed acyclic graph in CSR form. Vertices are relabeled by a degeneracy
// ordering, so every edge (u, v) satisfies u < v. The out-degree of every
// vertex is therefore bounded by the degeneracy of the undirected graph.
struct DagGraph {
  int64_t n = 0;              // number of vertices
  int64_t m = 0;              // number of DAG edges (= undirected edges)
  int64_t max_out = 0;        // maximum out-degree
  std::vector<int64_t> row;   // n + 1 offsets into col
  std::vector<int64_t> col;   // m out-neighbors, sorted ascending per vertex
};

// R-MAT graph generator (Chakrabarti et al.) with 2^scale vertices and
// edge_factor * 2^scale sampled edges. Self loops and duplicate edges are
// removed, so the resulting undirected graph is simple.
static DagGraph build_dag(int scale, int edge_factor, uint64_t seed) {
  const int64_t n = int64_t(1) << scale;
  const int64_t target = int64_t(edge_factor) * n;
  const double pa = 0.57, pb = 0.19, pc = 0.19;

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);

  std::vector<std::pair<int64_t, int64_t>> edges;
  edges.reserve(target);
  for (int64_t e = 0; e < target; e++) {
    int64_t u = 0, v = 0;
    for (int b = scale - 1; b >= 0; b--) {
      const double r = unif(rng);
      const int64_t bit = int64_t(1) << b;
      if (r < pa) {
      } else if (r < pa + pb) {
        v |= bit;
      } else if (r < pa + pb + pc) {
        u |= bit;
      } else {
        u |= bit;
        v |= bit;
      }
    }
    if (u != v) edges.emplace_back(std::min(u, v), std::max(u, v));
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  // Undirected adjacency in CSR form.
  std::vector<int64_t> deg(n, 0);
  for (auto &e : edges) { deg[e.first]++; deg[e.second]++; }
  std::vector<int64_t> arow(n + 1, 0);
  for (int64_t v = 0; v < n; v++) arow[v + 1] = arow[v] + deg[v];
  std::vector<int64_t> adj(arow[n]);
  {
    std::vector<int64_t> fill(arow.begin(), arow.end() - 1);
    for (auto &e : edges) {
      adj[fill[e.first]++] = e.second;
      adj[fill[e.second]++] = e.first;
    }
  }

  // Degeneracy ordering (Batagelj and Zaversnik bucket peeling).
  std::vector<int64_t> cdeg(deg);
  int64_t md = 0;
  for (int64_t v = 0; v < n; v++) md = std::max(md, cdeg[v]);
  std::vector<int64_t> bin(md + 1, 0), pos(n), vert(n);
  for (int64_t v = 0; v < n; v++) bin[cdeg[v]]++;
  {
    int64_t start = 0;
    for (int64_t d = 0; d <= md; d++) {
      const int64_t num = bin[d];
      bin[d] = start;
      start += num;
    }
  }
  for (int64_t v = 0; v < n; v++) {
    pos[v] = bin[cdeg[v]];
    vert[pos[v]] = v;
    bin[cdeg[v]]++;
  }
  for (int64_t d = md; d >= 1; d--) bin[d] = bin[d - 1];
  bin[0] = 0;
  for (int64_t i = 0; i < n; i++) {
    const int64_t v = vert[i];
    for (int64_t a = arow[v]; a < arow[v + 1]; a++) {
      const int64_t u = adj[a];
      if (cdeg[u] > cdeg[v]) {
        const int64_t du = cdeg[u];
        const int64_t pu = pos[u];
        const int64_t pw = bin[du];
        const int64_t w = vert[pw];
        if (u != w) {
          pos[u] = pw; vert[pu] = w;
          pos[w] = pu; vert[pw] = u;
        }
        bin[du]++;
        cdeg[u]--;
      }
    }
  }
  std::vector<int64_t> rank(n);
  for (int64_t i = 0; i < n; i++) rank[vert[i]] = i;

  // Orient every undirected edge from the lower rank to the higher rank.
  DagGraph g;
  g.n = n;
  g.m = static_cast<int64_t>(edges.size());
  std::vector<int64_t> odeg(n, 0);
  for (auto &e : edges) {
    const int64_t a = rank[e.first], b = rank[e.second];
    odeg[std::min(a, b)]++;
  }
  g.row.assign(n + 1, 0);
  for (int64_t v = 0; v < n; v++) {
    g.row[v + 1] = g.row[v] + odeg[v];
    g.max_out = std::max(g.max_out, odeg[v]);
  }
  g.col.assign(g.m, 0);
  {
    std::vector<int64_t> fill(g.row.begin(), g.row.end() - 1);
    for (auto &e : edges) {
      const int64_t a = rank[e.first], b = rank[e.second];
      g.col[fill[std::min(a, b)]++] = std::max(a, b);
    }
  }
  for (int64_t v = 0; v < n; v++)
    std::sort(g.col.begin() + g.row[v], g.col.begin() + g.row[v + 1]);
  return g;
}

// Pascal triangle, row-major with stride (kcols). Entries use unsigned
// wrap-around arithmetic; any entry whose true value fits in 64 bits is exact.
static std::vector<uint64_t> make_binomial_table(int rows, int kcols) {
  std::vector<uint64_t> t(static_cast<size_t>(rows) * kcols, 0);
  for (int r = 0; r < rows; r++) {
    t[r * kcols + 0] = 1;
    for (int c = 1; c < kcols; c++) {
      if (r == 0) break;
      t[r * kcols + c] = t[(r - 1) * kcols + c - 1] + t[(r - 1) * kcols + c];
    }
  }
  return t;
}

// Sequential reference: enumerate k-cliques with the classic kClist-style
// recursion on the DAG (no pivoting). Independent of the GPU algorithm.
static uint64_t count_rec(const DagGraph &g, const std::vector<int64_t> &cand,
                          int need) {
  if (need == 1) return cand.size();
  uint64_t total = 0;
  std::vector<int64_t> next;
  for (size_t i = 0; i < cand.size(); i++) {
    const int64_t v = cand[i];
    if (static_cast<int>(cand.size() - i - 1) < need - 1) break;
    next.clear();
    std::set_intersection(cand.begin() + i + 1, cand.end(),
                          g.col.begin() + g.row[v], g.col.begin() + g.row[v + 1],
                          std::back_inserter(next));
    if (static_cast<int>(next.size()) < need - 1) continue;
    total += count_rec(g, next, need - 1);
  }
  return total;
}

static uint64_t count_kcliques_reference(const DagGraph &g, int k) {
  uint64_t total = 0;
  for (int64_t u = 0; u < g.n; u++) {
    std::vector<int64_t> cand(g.col.begin() + g.row[u], g.col.begin() + g.row[u + 1]);
    if (static_cast<int>(cand.size()) < k - 1) continue;
    total += count_rec(g, cand, k - 1);
  }
  return total;
}

#endif
