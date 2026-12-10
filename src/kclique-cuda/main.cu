// k-clique counting with pivot-based recursion (Clover / Pivoter style).
//
// A thread block processes one root vertex of a degeneracy-oriented DAG. The
// subgraph induced by the out-neighbors of the root is stored as a bitset
// adjacency matrix. The recursion tree is expanded breadth-first in
// barrier-separated rounds (until every remaining node is small or the task
// list is full) so that the threads of the block share the
// large subtrees; the remaining small subtrees are searched sequentially by
// individual threads with an explicit frame stack, because device-side
// recursion is not portable.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda.h>
#include "reference.h"

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t err_ = (call);                                               \
    if (err_ != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),  \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// Index of the lowest set bit (bits must be nonzero).
__device__ __forceinline__ int ctz64(uint64_t x) {
  return __ffsll(static_cast<unsigned long long>(x)) - 1;
}

// One level of the explicit recursion stack.
struct Frame {
  uint64_t acc;  // sum of counts returned by children
  int cs;        // clique size so far (root + pivots + holds)
  int np;        // number of pivots (vertices that may or may not be taken)
  int p;         // pivot (local index) in the loop stage, -1 on entry
  int cur;       // last non-neighbor visited in the loop stage
};

// Evaluate a search node with candidate set P, clique size cs and np pivots.
// Returns true if the count of the node is known without branching (stored
// in *ret). Otherwise returns false and reports the candidate count and the
// pivot (the candidate with the largest degree inside P).
__device__ bool eval_node(const uint64_t *P, int64_t cs, int64_t np,
                          const uint64_t *adj, const uint64_t *binom,
                          int bstride, int k, int W, uint64_t *ret,
                          int64_t *nv_out, int64_t *pivot_out) {
  int64_t nv = 0;
  for (int w = 0; w < W; w++) nv += __popcll(P[w]);
  const int64_t holds = cs - np;

  if (nv + cs < k) {
    *ret = 0;
    return true;
  }
  if (nv == 0 || holds == k) {
    const int64_t r = k - holds;
    *ret = (r >= 0 && r <= np) ? binom[np * bstride + r] : 0;
    return true;
  }
  if (holds == k - 1) {
    *ret = static_cast<uint64_t>(nv + np);
    return true;
  }
  if (holds == k - 2) {
    uint64_t sumdeg = 0;
    for (int w = 0; w < W; w++) {
      uint64_t bits = P[w];
      while (bits) {
        const int v = w * 64 + ctz64(bits);
        bits &= bits - 1;
        for (int w2 = 0; w2 < W; w2++)
          sumdeg += __popcll(adj[v * W + w2] & P[w2]);
      }
    }
    const uint64_t edges = sumdeg / 2;
    *ret = static_cast<uint64_t>(np) * static_cast<uint64_t>(np - 1) / 2 +
           edges + static_cast<uint64_t>(nv) * static_cast<uint64_t>(np);
    return true;
  }
  // Pivot: vertex of maximum degree inside P.
  int64_t best = -1;
  int64_t bestd = -1;
  for (int w = 0; w < W; w++) {
    uint64_t bits = P[w];
    while (bits) {
      const int v = w * 64 + ctz64(bits);
      bits &= bits - 1;
      int64_t d = 0;
      for (int w2 = 0; w2 < W; w2++) d += __popcll(adj[v * W + w2] & P[w2]);
      if (d > bestd) {
        bestd = d;
        best = v;
      }
    }
  }
  *nv_out = nv;
  *pivot_out = best;
  return false;
}

// Count the k-cliques of the subtree whose candidate set is already stored
// in pstk[0..W). cs0 and np0 describe the subtree root. The per-thread stacks
// pstk, nnstk and fr are private to the calling thread.
__device__ uint64_t dfs_subtree(uint64_t *pstk, uint64_t *nnstk, Frame *fr,
                                int64_t cs0, int64_t np0, const uint64_t *adj,
                                const uint64_t *binom, int bstride, int k, int W,
                                int64_t D, int *err) {
  fr[0].cs = static_cast<int>(cs0);
  fr[0].np = static_cast<int>(np0);
  fr[0].p = -1;
  fr[0].cur = -1;
  fr[0].acc = 0;
  int64_t top = 0;

  while (true) {
    Frame &f = fr[top];
    const uint64_t *P = pstk + top * W;
    bool done = false;
    uint64_t ret = 0;

    if (f.p < 0) {
      int64_t nv, best;
      const int64_t cs = f.cs;
      const int64_t np = f.np;
      if (eval_node(P, cs, np, adj, binom, bstride, k, W, &ret, &nv, &best)) {
        done = true;
      } else {
        if (top + 1 >= D) {
          *err = 1;
          return 0;
        }
        uint64_t *NN = nnstk + top * W;
        uint64_t *CP = pstk + (top + 1) * W;
        const uint64_t *PA = adj + best * W;
        for (int w = 0; w < W; w++) {
          NN[w] = P[w] & ~PA[w];   // non-neighbors of the pivot (incl. pivot)
          CP[w] = P[w] & PA[w];    // include branch: candidates = N(pivot)
        }
        f.p = static_cast<int>(best);
        f.cur = -1;
        f.acc = 0;
        top++;
        fr[top].cs = static_cast<int>(cs + 1);
        fr[top].np = static_cast<int>(np + 1);
        fr[top].p = -1;
        fr[top].cur = -1;
        fr[top].acc = 0;
        continue;
      }
    } else {
      // Loop stage: exclude-pivot branch, one child per non-neighbor v != p.
      // Child candidates: (P & N(v)) minus non-neighbors of the pivot below v.
      const uint64_t *NN = nnstk + top * W;
      const int64_t p = f.p;
      const int64_t start = f.cur + 1;
      int64_t found = -1;
      for (int64_t w = start >> 6; w < W && found < 0; w++) {
        uint64_t bits = NN[w];
        if (w == (start >> 6)) bits &= (~0ULL) << (start & 63);
        if (w == (p >> 6)) bits &= ~(1ULL << (p & 63));
        if (bits) found = w * 64 + ctz64(bits);
      }
      if (found < 0) {
        ret = f.acc;
        done = true;
      } else {
        if (top + 1 >= D) {
          *err = 1;
          return 0;
        }
        f.cur = static_cast<int>(found);
        uint64_t *CP = pstk + (top + 1) * W;
        const uint64_t *VA = adj + found * W;
        const int64_t fw = found >> 6;
        for (int64_t w = 0; w < W; w++) {
          uint64_t mask = (w < fw) ? ~0ULL
                        : (w == fw ? ((1ULL << (found & 63)) - 1) : 0ULL);
          CP[w] = P[w] & VA[w] & ~(NN[w] & mask);
        }
        const int64_t cs = f.cs;
        const int64_t np = f.np;
        top++;
        fr[top].cs = static_cast<int>(cs + 1);
        fr[top].np = static_cast<int>(np);
        fr[top].p = -1;
        fr[top].cur = -1;
        fr[top].acc = 0;
        continue;
      }
    }

    if (done) {
      if (top == 0) return ret;
      top--;
      fr[top].acc += ret;
    }
  }
}

// Launch configuration: threads per block, maximum number of blocks, capacity
// of each per-block task list, and the minimum candidate-set size for which a
// search node is expanded breadth-first (smaller nodes are searched depth-first
// by the thread that claimed them).
constexpr int kBlock = 256;
constexpr int kMaxBlocks = 1024;
constexpr int kTaskCap = 2048;
constexpr int kTheta = 8;
constexpr int kWarmup = 100;  // untimed launches before timing

// One thread block per root vertex. Task record layout: W words of candidate
// set, then cs, then np.
__global__ void kclique_kernel(int64_t n, int64_t n_max, const int64_t *row,
                               const int64_t *col, const uint64_t *binom,
                               int bstride, int k, int W, int64_t D,
                               int cap, int theta,
                               uint64_t *block_scratch, uint64_t *thread_scratch,
                               Frame *frames, const int64_t *order,
                               unsigned long long *total, int *err) {
  __shared__ unsigned long long s_sum;
  __shared__ int s_next;
  __shared__ int s_tail;

  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const int rec = W + 2;
  const int64_t words_block = n_max * W + 2 * static_cast<int64_t>(cap) * rec;
  uint64_t *adj = block_scratch + static_cast<int64_t>(blockIdx.x) * words_block;
  uint64_t *list0 = adj + n_max * W;
  uint64_t *list1 = list0 + static_cast<int64_t>(cap) * rec;
  const int64_t tglob = static_cast<int64_t>(blockIdx.x) * nt + tid;
  uint64_t *pstk = thread_scratch + tglob * 2 * D * W;
  uint64_t *nnstk = pstk + D * W;
  Frame *fr = frames + tglob * D;

  unsigned long long block_total = 0;  // meaningful in thread 0 only
  // Roots are visited in decreasing out-degree order, strided over the blocks.
  for (int64_t ri = blockIdx.x; ri < n; ri += gridDim.x) {
    const int64_t u = order[ri];
    if (tid == 0) s_sum = 0;

    const int64_t b0 = row[u];
    const int nv = static_cast<int>(row[u + 1] - b0);
    const int64_t *nb = col + b0;
    if (nv < k - 1) continue;  // uniform across the block

    // Local adjacency of the out-neighborhood of u.
    for (int64_t idx = tid; idx < static_cast<int64_t>(nv) * W; idx += nt)
      adj[idx] = 0;
    __syncthreads();
    // Phase 1: row i gets its bits j > i (out-neighbors of v_i inside N+(u)).
    // Only the owning thread writes a row, so no atomics are needed.
    for (int i = tid; i < nv; i += nt) {
      const int64_t v = nb[i];
      int64_t a = row[v];
      const int64_t ae = row[v + 1];
      int j = i + 1;
      while (a < ae && j < nv) {
        const int64_t x = col[a];
        const int64_t y = nb[j];
        if (x < y) {
          a++;
        } else if (y < x) {
          j++;
        } else {
          adj[i * W + (j >> 6)] |= 1ULL << (j & 63);
          a++;
          j++;
        }
      }
    }
    __syncthreads();
    // Phase 2: mirror the upper triangle into the lower triangle of each row.
    for (int i = tid; i < nv; i += nt) {
      for (int j = 0; j < i; j++) {
        if ((adj[j * W + (i >> 6)] >> (i & 63)) & 1ULL)
          adj[i * W + (j >> 6)] |= 1ULL << (j & 63);
      }
    }

    // Seed the task list with the root node: all local vertices, cs = 1.
    uint64_t *cur = list0;
    uint64_t *nxt = list1;
    int ncur = 1;
    if (tid == 0) {
      for (int w = 0; w < W; w++)
        cur[w] = (w < (nv >> 6)) ? ~0ULL
               : (w == (nv >> 6) ? ((1ULL << (nv & 63)) - 1) : 0ULL);
      cur[W] = 1;
      cur[W + 1] = 0;
    }
    __syncthreads();

    unsigned long long local = 0;
    while (ncur > 0) {
      if (tid == 0) {
        s_next = 0;
        s_tail = 0;
      }
      __syncthreads();
      while (true) {
        const int j = atomicAdd(&s_next, 1);
        if (j >= ncur) break;
        uint64_t *tr = cur + static_cast<int64_t>(j) * rec;
        const int64_t cs = static_cast<int64_t>(tr[W]);
        const int64_t np = static_cast<int64_t>(tr[W + 1]);
        uint64_t ret;
        int64_t nvt, piv;
        if (eval_node(tr, cs, np, adj, binom, bstride, k, W, &ret, &nvt, &piv)) {
          local += ret;
          continue;
        }
        bool handled = false;
        if (nvt >= theta) {
          // Children: the include branch plus one per non-neighbor of the
          // pivot (the pivot itself is a non-neighbor but is skipped).
          const uint64_t *PA = adj + piv * W;
          int cnt = 0;
          for (int w = 0; w < W; w++) {
            const uint64_t nn = tr[w] & ~PA[w];
            cnt += __popcll(nn);
            nnstk[w] = nn;
          }
          int base = -1;
          int old = atomicAdd(&s_tail, 0);
          while (old + cnt <= cap) {
            const int seen = atomicCAS(&s_tail, old, old + cnt);
            if (seen == old) {
              base = old;
              break;
            }
            old = seen;
          }
          if (base >= 0) {
            uint64_t *c = nxt + static_cast<int64_t>(base) * rec;
            for (int w = 0; w < W; w++) c[w] = tr[w] & PA[w];
            c[W] = static_cast<uint64_t>(cs + 1);
            c[W + 1] = static_cast<uint64_t>(np + 1);
            int slot = base + 1;
            for (int w = 0; w < W; w++) {
              uint64_t bits = nnstk[w];
              if (w == (piv >> 6)) bits &= ~(1ULL << (piv & 63));
              while (bits) {
                const int v = w * 64 + ctz64(bits);
                bits &= bits - 1;
                uint64_t *cc = nxt + static_cast<int64_t>(slot) * rec;
                const int fw = v >> 6;
                for (int w2 = 0; w2 < W; w2++) {
                  const uint64_t mask = (w2 < fw) ? ~0ULL
                                      : (w2 == fw ? ((1ULL << (v & 63)) - 1) : 0ULL);
                  cc[w2] = tr[w2] & adj[v * W + w2] & ~(nnstk[w2] & mask);
                }
                cc[W] = static_cast<uint64_t>(cs + 1);
                cc[W + 1] = static_cast<uint64_t>(np);
                slot++;
              }
            }
            handled = true;
          }
        }
        if (!handled) {
          for (int w = 0; w < W; w++) pstk[w] = tr[w];
          local += dfs_subtree(pstk, nnstk, fr, cs, np, adj, binom, bstride, k, W, D, err);
        }
      }
      __syncthreads();
      const int ncount = s_tail;
      __syncthreads();
      uint64_t *tmp = cur;
      cur = nxt;
      nxt = tmp;
      ncur = ncount;
    }
    atomicAdd(&s_sum, local);
    __syncthreads();
    if (tid == 0) block_total += s_sum;
  }
  if (tid == 0 && block_total) atomicAdd(total, block_total);
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    printf("Usage: %s <log2 of vertex count> <edge factor> <clique size k> <repeat>\n",
           argv[0]);
    return 1;
  }
  const int scale = atoi(argv[1]);
  const int edge_factor = atoi(argv[2]);
  const int k = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
  if (scale < 1 || scale > 30 || edge_factor < 1 || k < 3 || k > 64 || repeat < 1) {
    printf("Invalid arguments\n");
    return 1;
  }

  DagGraph g = build_dag(scale, edge_factor, 123);
  printf("Graph: %" PRId64 " vertices, %" PRId64 " undirected edges, max out-degree %" PRId64 "\n",
         g.n, g.m, g.max_out);
  printf("Clique size k = %d\n", k);

  // Host reference (independent algorithm).
  const uint64_t expected = count_kcliques_reference(g, k);

  const int64_t n_max = std::max<int64_t>(g.max_out, 1);
  const int W = static_cast<int>((n_max + 63) / 64);
  const int64_t D = n_max + k + 4;  // frame-stack depth bound
  const int bstride = k + 1;
  const std::vector<uint64_t> binom_host = make_binomial_table(n_max + 2, bstride);

  const int block = kBlock;
  const int cap = kTaskCap;
  const int theta = kTheta;
  const int64_t grid = std::min<int64_t>(g.n, kMaxBlocks);
  const int64_t T = grid * block;
  const int rec = W + 2;
  const int64_t words_block = n_max * W + 2 * static_cast<int64_t>(cap) * rec;
  const int64_t words_thread = 2 * D * W;
  printf("Scratch: %.2f MB\n",
         static_cast<double>(grid * words_block * sizeof(uint64_t) +
                             T * words_thread * sizeof(uint64_t) +
                             T * D * sizeof(Frame)) / (1 << 20));

  int64_t *d_row, *d_col, *d_order;
  uint64_t *d_binom, *d_block_scratch, *d_thread_scratch;
  Frame *d_frames;
  unsigned long long *d_total;
  int *d_err;
  CHECK_CUDA(cudaMalloc(&d_row, (g.n + 1) * sizeof(int64_t)));
  CHECK_CUDA(cudaMalloc(&d_col, std::max<int64_t>(g.m, 1) * sizeof(int64_t)));
  CHECK_CUDA(cudaMalloc(&d_order, g.n * sizeof(int64_t)));
  CHECK_CUDA(cudaMalloc(&d_binom, binom_host.size() * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_block_scratch, grid * words_block * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_thread_scratch, T * words_thread * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_frames, T * D * sizeof(Frame)));
  CHECK_CUDA(cudaMalloc(&d_total, sizeof(unsigned long long)));
  CHECK_CUDA(cudaMalloc(&d_err, sizeof(int)));
  CHECK_CUDA(cudaMemcpy(d_row, g.row.data(), (g.n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
  if (g.m > 0)
    CHECK_CUDA(cudaMemcpy(d_col, g.col.data(), g.m * sizeof(int64_t), cudaMemcpyHostToDevice));
  {
    // Process the roots with the largest out-neighborhoods first.
    std::vector<int64_t> order(g.n);
    for (int64_t v = 0; v < g.n; v++) order[v] = v;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
      return (g.row[a + 1] - g.row[a]) > (g.row[b + 1] - g.row[b]);
    });
    CHECK_CUDA(cudaMemcpy(d_order, order.data(), g.n * sizeof(int64_t), cudaMemcpyHostToDevice));
  }
  CHECK_CUDA(cudaMemcpy(d_binom, binom_host.data(), binom_host.size() * sizeof(uint64_t),
                        cudaMemcpyHostToDevice));

  // Warm-up launches (not timed).
  for (int w = 0; w < kWarmup; w++) {
    kclique_kernel<<<grid, block>>>(g.n, n_max, d_row, d_col, d_binom, bstride, k, W,
                                    D, cap, theta, d_block_scratch,
                                    d_thread_scratch, d_frames, d_order, d_total, d_err);
  }
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  double total_ms = 0.0;
  unsigned long long result = 0;
  int err = 0;
  for (int r = 0; r < repeat; r++) {
    CHECK_CUDA(cudaMemset(d_total, 0, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_err, 0, sizeof(int)));
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    kclique_kernel<<<grid, block>>>(g.n, n_max, d_row, d_col, d_binom, bstride, k, W,
                                    D, cap, theta, d_block_scratch,
                                    d_thread_scratch, d_frames, d_order, d_total, d_err);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK_CUDA(cudaMemcpy(&result, d_total, sizeof(result), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&err, d_err, sizeof(err), cudaMemcpyDeviceToHost));
    if (err) {
      printf("Frame stack overflow (internal error)\n");
      return 1;
    }
  }

  printf("Average execution time of the fast solve: %f (ms)\n", total_ms / repeat);
  printf("Number of %d-cliques: %llu (reference: %llu)\n", k, result,
         static_cast<unsigned long long>(expected));
  const bool pass = (static_cast<uint64_t>(result) == expected);
  printf("%s\n", pass ? "PASS" : "FAIL");

  CHECK_CUDA(cudaFree(d_row));
  CHECK_CUDA(cudaFree(d_col));
  CHECK_CUDA(cudaFree(d_order));
  CHECK_CUDA(cudaFree(d_binom));
  CHECK_CUDA(cudaFree(d_block_scratch));
  CHECK_CUDA(cudaFree(d_thread_scratch));
  CHECK_CUDA(cudaFree(d_frames));
  CHECK_CUDA(cudaFree(d_total));
  CHECK_CUDA(cudaFree(d_err));
  return pass ? 0 : 1;
}
