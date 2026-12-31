// CPU reference for the x-drop extension, used to verify the GPU results
#ifndef LOGAN_REFERENCE_H
#define LOGAN_REFERENCE_H

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

struct RefExtension { int score, cols, rows; };

// An antidiagonal of the DP matrix. Cell (row, col) with row + col = d is stored
// at index col. Cells outside of columns lo..hi are undefined.
struct RefAntidiag
{
  std::vector<int> cell;
  int lo, hi;
};

// Extend an alignment from (0, 0) along two sequences of lengths nq and nt, with
// scores 1 (match), -1 (mismatch) and -1 (gap). query(i) and target(i) return the
// i-th character counted from the seed. Cells whose score is more than xdrop below
// the best score of the previous antidiagonals are dropped.
template <typename Query, typename Target>
RefExtension ref_extend(const Query &query, const int nq,
                        const Target &target, const int nt, const int xdrop)
{
  if (nq == 0 || nt == 0) return {0, 0, 0};

  const int undef = -1000000;
  RefAntidiag a, b, c;
  a.cell.resize(nq + 2); b.cell.resize(nq + 2); c.cell.resize(nq + 2);
  RefAntidiag *d2 = &a, *d1 = &b, *d0 = &c;  // antidiagonals d-2, d-1 and d

  d2->lo = 0; d2->hi = -1;
  d1->lo = d1->hi = 0; d1->cell[0] = 0;
  d0->lo = 0; d0->hi = 1; d0->cell[0] = d0->cell[1] = -1;

  int d = 1, best = 0;
  int first = 1, last = 1;  // interior columns to compute on the next antidiagonal

  while (first <= last) {
    d++;
    RefAntidiag *t = d2; d2 = d1; d1 = d0; d0 = t;

    d0->lo = first - 1;
    d0->hi = last + 1;
    const int limit = best - xdrop;

    // first row and first column
    d0->cell[d0->lo] = (d0->lo == 0 && -d > limit) ? -d : undef;
    d0->cell[d0->hi] = (d0->hi == d && -d > limit) ? -d : undef;

    for (int col = first; col <= last; col++) {
      const int row = d - col;
      const int gap = std::max(d1->cell[col - 1], d1->cell[col]) - 1;
      const int diag = d2->cell[col - 1] + (query(col - 1) == target(row - 1) ? 1 : -1);
      const int s = std::max(gap, diag);
      d0->cell[col] = s < limit ? undef : s;
    }
    for (int col = d0->lo; col <= d0->hi; col++) best = std::max(best, d0->cell[col]);

    // drop the undefined cells at both ends
    const int end = last + 1;
    while (first <= end && d0->cell[first] == undef &&
           first - 1 <= d1->hi && d1->cell[first - 1] == undef) first++;
    last = end;
    while (last >= d0->lo + 1 && d0->cell[last - 1] == undef &&
           d1->cell[last - 1] == undef) last--;

    // stay inside of the matrix
    first = std::max(first, d + 1 - nt);
    last = std::min(last, nq);
  }

  // the end of a sequence was reached
  int col = d0->hi - 1;
  if (d0->cell[col] != undef) return {d0->cell[col], col, d - col};
  col = d1->hi - 1;
  if (d1->cell[col] != undef) return {d1->cell[col], col, d - 1 - col};
  if (d1->hi - d1->lo >= 2 && d1->cell[col - 1] != undef)
    return {d1->cell[col - 1], col - 1, d - col};

  // all cells were dropped: use the last antidiagonal with defined cells
  RefExtension e = {undef, 0, 0};
  for (col = d2->lo; col <= d2->hi; col++)
    if (d2->cell[col] > e.score) e = {d2->cell[col], col, d - 2 - col};
  return e;
}

// alignments: query, seed position, target, seed position and strand of each pair
// scores, seeds: alignment scores and extended seeds from the GPU
// All values are integers, so they must match exactly. Every tenth alignment is
// verified when there are more than 10000 of them, as the CPU is much slower.
template <typename Seed>
bool verify(const std::vector<std::vector<std::string>> &alignments,
            const std::vector<int> &scores, const std::vector<Seed> &seeds,
            const int ksize, const int xdrop)
{
  const int n = alignments.size();
  if (n == 0) {
    printf("No alignments to verify\n");
    return false;
  }

  const int stride = n > 10000 ? 10 : 1;
  int count = 0, errors = 0;
  #pragma omp parallel for schedule(dynamic, 16) reduction(+:count, errors)
  for (int i = 0; i < n; i += stride) {
    const std::string &q = alignments[i][0];
    std::string t = alignments[i][2];
    const int posV = std::stoi(alignments[i][1]);
    int posH = std::stoi(alignments[i][3]);
    if (alignments[i][4] == "c") {
      std::reverse(t.begin(), t.end());
      for (char &b : t) b = b == 'A' ? 'T' : b == 'T' ? 'A' : b == 'G' ? 'C' : 'G';
      posH = (int)t.size() - posH - ksize;
    }
    const int endV = posV + ksize, endH = posH + ksize;

    const RefExtension l = ref_extend([&](int k) { return q[posV - 1 - k]; }, posV,
                                      [&](int k) { return t[posH - 1 - k]; }, posH, xdrop);
    const RefExtension r = ref_extend([&](int k) { return q[endV + k]; }, (int)q.size() - endV,
                                      [&](int k) { return t[endH + k]; }, (int)t.size() - endH, xdrop);

    count++;
    if (scores[i] != l.score + r.score + ksize ||
        seeds[i].beginPositionV != posV - l.cols || seeds[i].beginPositionH != posH - l.rows ||
        seeds[i].endPositionV != endV + r.cols || seeds[i].endPositionH != endH + r.rows)
      errors++;
  }
  printf("Verified %d of %d alignments: %d mismatches\n", count, n, errors);
  return errors == 0;
}

#endif
