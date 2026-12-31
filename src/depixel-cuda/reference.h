// Check the output of the GPU kernels against a CPU reference
#ifndef DEPIXEL_REFERENCE_H
#define DEPIXEL_REFERENCE_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

// The eight neighbors of a pixel in the order of the connectivity bits:
// upper left, upper, upper right, right, lower right, lower, lower left, left.
// The neighbor in the direction opposite to d is (d + 4) % 8.
static const int ref_drow[8] = {-1, -1, -1, 0, 1, 1, 1, 0};
static const int ref_dcol[8] = {-1, 0, 1, 1, 1, 0, -1, -1};

// Two pixels are connected when their Y, U and V differ by at most 48, 7 and 6
inline bool ref_similar(const unsigned int a, const unsigned int b)
{
  static const int limit[3] = {48, 7, 6};
  for (int c = 0; c < 3; c++) {
    const int d = (int)((a >> (8 * c)) & 0xff) - (int)((b >> (8 * c)) & 0xff);
    if (abs(d) > limit[c]) return false;
  }
  return true;
}

// Number of steps along the curve that leaves (row, col) in direction 'from',
// followed away from 'from' while the nodes have exactly two edges
inline int ref_curve(const std::vector<unsigned char> &con, const int w,
                     int row, int col, int from, int length, const int max_length)
{
  while (length < max_length) {
    const int edges = con[(size_t)row * w + col];
    int valence = 0, next = -1;
    for (int d = 0; d < 8; d++) {
      if ((edges >> d) & 1) {
        valence++;
        if (d != from) next = d;
      }
    }
    if (valence != 2) break;
    row += ref_drow[next];
    col += ref_dcol[next];
    from = (next + 4) % 8;
    length++;
  }
  return length;
}

// img: w * h pixels, 'stride' floats apart, that start with the R, G, B channels
// out: the result of the GPU, with YUV in bits 8 to 31 and the edges in bits 0 to 7
//
// The YUV values are truncated to integers, so rounding on the GPU may move a
// value that lies next to an integer to the other side. They are therefore
// compared with a small tolerance before the truncation. The edges depend only
// on the integer YUV values. They are computed from the checked YUV values and
// must match exactly.
inline bool verify(const float *img, const size_t stride, const unsigned int *out,
                   const int w, const int h)
{
  const size_t size = (size_t)w * h;

  // The single-precision error is below 3e-7 before the scaling by 255
  const double tol = 1e-4;
  size_t yuv_errors = 0;
  std::vector<unsigned int> yuv(size);

  for (size_t i = 0; i < size; i++) {
    const double r = img[i * stride], g = img[i * stride + 1], b = img[i * stride + 2];
    const double y = 0.299 * r + 0.587 * g + 0.114 * b;
    const double v[3] = {y, 0.713 * (r - y) + 0.5, 0.564 * (b - y) + 0.5};
    yuv[i] = out[i] >> 8;
    bool ok = true;
    for (int c = 0; c < 3; c++) {
      const double s = 255.0 * fmin(fmax(v[c], 0.0), 1.0);
      const int q = (yuv[i] >> (8 * c)) & 0xff;
      if (q < (int)floor(fmax(s - tol, 0.0)) || q > (int)floor(s + tol)) ok = false;
    }
    if (!ok) yuv_errors++;
  }

  // connectivity of the similarity graph
  std::vector<unsigned char> con(size);
  for (int row = 0; row < h; row++) {
    for (int col = 0; col < w; col++) {
      const size_t i = (size_t)row * w + col;
      int edges = 0;
      for (int d = 0; d < 8; d++) {
        const int r = row + ref_drow[d], c = col + ref_dcol[d];
        if (r >= 0 && r < h && c >= 0 && c < w &&
            ref_similar(yuv[i], yuv[(size_t)r * w + c])) edges |= 1 << d;
      }
      con[i] = edges;
    }
  }

  // Each output pixel describes the 2x2 cell whose upper left node is the pixel
  size_t edge_errors = 0;
  for (int row = 0; row < h; row++) {
    for (int col = 0; col < w; col++) {
      const size_t ul = (size_t)row * w + col;
      unsigned int expected = 0;

      if (row < h - 1 && col < w - 1) {
        const size_t ur = ul + 1, ll = ul + w, lr = ll + 1;
        const bool top = (con[ul] >> 3) & 1, left = (con[ul] >> 5) & 1;
        const bool right = (con[lr] >> 1) & 1, bottom = (con[lr] >> 7) & 1;
        bool diag_l = (con[ul] >> 4) & 1;  // upper left to lower right
        bool diag_r = (con[ur] >> 6) & 1;  // upper right to lower left

        if (diag_l && diag_r) {
          if ((top || left) && (top || right)) {
            // fully connected: both diagonals are redundant
            diag_l = diag_r = false;
          } else {
            int weight_l = 0, weight_r = 0;

            // islands: keep the diagonal that is the only edge of a node
            if (con[ul] == 1 << 4) weight_l += 5;
            if (con[ur] == 1 << 6) weight_r += 5;

            // sparse pixels: keep the diagonal of the rarer color in the 8x8 window
            int count_l = 0, count_r = 0;
            for (int r = row - 3; r <= row + 4; r++) {
              for (int c = col - 3; c <= col + 4; c++) {
                if (r < 0 || r >= h || c < 0 || c >= w) continue;
                const size_t k = (size_t)r * w + c;
                if (k == ul || k == ur) continue;
                count_l += ref_similar(yuv[ul], yuv[k]);
                count_r += ref_similar(yuv[ur], yuv[k]);
              }
            }
            if (count_l > count_r) weight_r += count_l - count_r;
            else weight_l += count_r - count_l;

            // curves: keep the diagonal of the longer curve
            const int max_length = w * h;
            int curve_l = ref_curve(con, w, row, col, 4, 1, max_length);
            curve_l = ref_curve(con, w, row + 1, col + 1, 0, curve_l, max_length);
            int curve_r = ref_curve(con, w, row, col + 1, 6, 1, max_length);
            curve_r = ref_curve(con, w, row + 1, col, 2, curve_r, max_length);
            if (curve_l > curve_r) weight_l += curve_l - curve_r;
            else weight_r += curve_r - curve_l;

            // both diagonals are kept on a tie
            if (weight_l > weight_r) diag_r = false;
            if (weight_r > weight_l) diag_l = false;
          }
        }
        expected = top | right << 1 | bottom << 2 | left << 3 | diag_l << 4 | diag_r << 5;
      }
      if ((out[ul] & 0xff) != expected) edge_errors++;
    }
  }

  if (yuv_errors || edge_errors)
    printf("Mismatched pixels: %zu (YUV), %zu (edges) of %zu\n",
           yuv_errors, edge_errors, size);
  return yuv_errors == 0 && edge_errors == 0;
}

#endif
