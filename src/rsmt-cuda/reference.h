// CPU reference verification for Rectilinear Steiner Minimum Tree (RSMT)
#ifndef RSMT_REFERENCE_H
#define RSMT_REFERENCE_H

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

inline ctype rsmt_mst_length(int nin, const ctype *x, const ctype *y)
{
  if (nin <= 1) return 0;
  std::vector<ctype> dist(nin, INT_MAX);
  std::vector<bool> used(nin, false);
  dist[0] = 0;
  ctype total = 0;
  for (int it = 0; it < nin; it++) {
    int u = -1;
    for (int i = 0; i < nin; i++) {
      if (!used[i] && (u < 0 || dist[i] < dist[u])) u = i;
    }
    used[u] = true;
    total += dist[u];
    for (int v = 0; v < nin; v++) {
      if (!used[v]) {
        ctype d = abs(x[u] - x[v]) + abs(y[u] - y[v]);
        if (d < dist[v]) dist[v] = d;
      }
    }
  }
  return total;
}

inline int rsmt_uf_find(std::vector<int> &parent, int a)
{
  while (parent[a] != a) {
    parent[a] = parent[parent[a]];
    a = parent[a];
  }
  return a;
}

inline bool verify(const int *idxin, const ctype *xin, const ctype *yin,
                   const int *idxout, const ctype *xout, const ctype *yout,
                   const edge *edges, int numnets)
{
  long total_mst = 0, total_steiner = 0;
  for (int i = 0; i < numnets; i++) {
    const int nin = idxin[i + 1] - idxin[i];
    const int nout = idxout[i + 1] - idxout[i];
    if (nout < nin) {
      printf("Net %d: output vertex count %d < input pin count %d\n", i, nout, nin);
      return false;
    }

    const ctype *ix = &xin[idxin[i]];
    const ctype *iy = &yin[idxin[i]];
    const ctype *ox = &xout[idxout[i]];
    const ctype *oy = &yout[idxout[i]];
    const edge *oe = &edges[idxout[i]];

    // 1. Original pins must be preserved in vertices 0..nin-1
    ctype minx = ix[0], maxx = ix[0], miny = iy[0], maxy = iy[0];
    for (int p = 0; p < nin; p++) {
      if (ox[p] != ix[p] || oy[p] != iy[p]) {
        printf("Net %d: pin %d mismatch\n", i, p);
        return false;
      }
      if (ix[p] < minx) minx = ix[p];
      if (ix[p] > maxx) maxx = ix[p];
      if (iy[p] < miny) miny = iy[p];
      if (iy[p] > maxy) maxy = iy[p];
    }

    // 2. Edges must form a connected spanning tree over all nout vertices
    std::vector<int> parent(nout);
    for (int v = 0; v < nout; v++) parent[v] = v;
    ctype len = 0;
    for (int e = 0; e < nout - 1; e++) {
      int u = oe[e].src, v = oe[e].dst;
      if (u < 0 || u >= nout || v < 0 || v >= nout) {
        printf("Net %d: edge %d has out-of-range vertex (%d, %d)\n", i, e, u, v);
        return false;
      }
      int ru = rsmt_uf_find(parent, u);
      int rv = rsmt_uf_find(parent, v);
      parent[ru] = rv;
      len += abs(ox[u] - ox[v]) + abs(oy[u] - oy[v]);
    }
    int root0 = rsmt_uf_find(parent, 0);
    for (int p = 1; p < nin; p++) {
      if (rsmt_uf_find(parent, p) != root0) {
        printf("Net %d: pin %d is disconnected from pin 0\n", i, p);
        return false;
      }
    }

    // 3. Wirelength must be between half-perimeter lower bound and MST upper bound
    const ctype hpwl = (maxx - minx) + (maxy - miny);
    const ctype mst = rsmt_mst_length(nin, ix, iy);
    if (len < hpwl || len > mst) {
      printf("Net %d: invalid wirelength %d (expected in [%d, %d])\n", i, len, hpwl, mst);
      return false;
    }
    total_mst += mst;
    total_steiner += len;
  }

  printf("Verified %d nets: Steiner wirelength %ld <= MST wirelength %ld\n",
         numnets, total_steiner, total_mst);
  return true;
}

#endif
