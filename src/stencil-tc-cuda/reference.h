// reference.h -- shared by the stencil-tc CUDA, HIP and SYCL variants.
// Single copy lives in src/stencil-tc-cuda; the HIP and SYCL variants include it
// via -I../stencil-tc-cuda (Makefile) or the CMake CUDA-variant include path.
#ifndef STENCIL_TC_REFERENCE_H
#define STENCIL_TC_REFERENCE_H

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

// Stencil shapes evaluated in the paper (arXiv:2603.00477).
enum StencilShape { SHAPE_BOX = 0, SHAPE_STAR = 1 };

// Fragment edge of the 16x16x16 fp16 matrix-multiply-accumulate.
constexpr int TC_TILE = 16;
// Output tile edge, and the required multiple for the problem size.
constexpr int TC_BLOCK = 64;
// Largest supported radius (paper: r in {1, 3, 7}).
constexpr int MAX_R = 7;

struct StencilArgs {
  int shape, r, dims, N, repeat;
  bool verify;
  int D, rz;
  size_t npts;
};

inline bool parse_stencil_int(const char *text, int &value) {
  char *end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || errno == ERANGE ||
      parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max())
    return false;
  value = static_cast<int>(parsed);
  return true;
}

// Validate the full problem before any allocation or device discovery.
// cuDNN and MIOpen take packed tensor strides as int, unlike oneDNN.
inline bool parse_stencil_args(int argc, char **argv, StencilArgs &args,
                               const char *int_stride_library = nullptr) {
  if (argc != 7) {
    std::fprintf(stderr,
                 "Usage: %s <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> "
                 "<size> <repeat> <verify 0|1>\n", argv[0]);
    return false;
  }
  int verify = 0;
  if (!parse_stencil_int(argv[1], args.shape) ||
      (args.shape != SHAPE_BOX && args.shape != SHAPE_STAR)) {
    std::fprintf(stderr, "shape must be 0 (box) or 1 (star)\n");
    return false;
  }
  if (!parse_stencil_int(argv[2], args.r) ||
      (args.r != 1 && args.r != 3 && args.r != MAX_R)) {
    std::fprintf(stderr, "radius must be 1, 3 or 7\n");
    return false;
  }
  if (!parse_stencil_int(argv[3], args.dims) || (args.dims != 2 && args.dims != 3)) {
    std::fprintf(stderr, "dims must be 2 or 3\n");
    return false;
  }
  if (!parse_stencil_int(argv[4], args.N) || args.N <= 0 || args.N % TC_BLOCK != 0) {
    std::fprintf(stderr, "size must be a positive int multiple of %d\n", TC_BLOCK);
    return false;
  }
  if (!parse_stencil_int(argv[5], args.repeat) || args.repeat <= 0) {
    std::fprintf(stderr, "repeat must be a positive int\n");
    return false;
  }
  if (!parse_stencil_int(argv[6], verify) || (verify != 0 && verify != 1)) {
    std::fprintf(stderr, "verify must be 0 or 1\n");
    return false;
  }
  args.verify = verify == 1;
  args.D = args.dims == 3 ? args.N : 1;
  args.rz = args.dims == 3 ? args.r : 0;

  const size_t n = args.N;
  const size_t d = args.D;
  const size_t max_size = std::numeric_limits<size_t>::max();
  if (n > max_size / n || n * n > max_size / d) {
    std::fprintf(stderr, "size overflows the stencil volume\n");
    return false;
  }
  args.npts = d * n * n;
  if (args.npts > max_size / sizeof(float)) {
    std::fprintf(stderr, "size overflows the stencil buffer size in bytes\n");
    return false;
  }
  // With batch and channel both 1, the largest packed stride is D * H * W.
  if (int_stride_library && args.npts > std::numeric_limits<int>::max()) {
    std::fprintf(stderr, "size exceeds the %s int tensor stride limit\n",
                 int_stride_library);
    return false;
  }
  // The host float vectors and signed pointer offsets may impose a tighter limit.
  if (args.npts > std::vector<float>().max_size() ||
      args.npts > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())) {
    std::fprintf(stderr, "size exceeds the stencil buffer indexing limit\n");
    return false;
  }
  return true;
}

// Deterministic small-integer weights in [-2, 2].
// Offsets (dz, dy, dx) lie in [-r, r]; 2D stencils use dz = 0.
// STAR keeps only offsets on a coordinate axis (at most one non-zero offset).
inline float stencil_weight(int shape, int dz, int dy, int dx) {
  if (shape == SHAPE_STAR) {
    const int nonzero = (dz != 0) + (dy != 0) + (dx != 0);
    if (nonzero > 1)
      return 0.0f;
  }
  const int v = (((7 * dz + 5 * dy + 3 * dx + 11) % 5) + 5) % 5; // 0..4
  return static_cast<float>(v - 2);
}

// Deterministic integer-valued input in [-6, 6]. Integers keep the fp16 inputs
// exact and make fp32 accumulation exact, so GPU results must match the CPU
// reference exactly.
inline float input_value(int z, int y, int x) {
  return static_cast<float>(((x * int64_t{17} + y * int64_t{31} +
                              z * int64_t{7}) % 13) - 6);
}

// Dense weights laid out as [dz][dy][dx] over [-rz,rz] x [-r,r] x [-r,r].
inline std::vector<float> dense_weights(int shape, int r, int rz) {
  const int nz = 2 * rz + 1;
  const int ny = 2 * r + 1;
  std::vector<float> w(static_cast<size_t>(nz) * ny * ny);
  for (int a = 0; a < nz; ++a)
    for (int b = 0; b < ny; ++b)
      for (int c = 0; c < ny; ++c)
        w[(a * ny + b) * ny + c] = stencil_weight(shape, a - rz, b - r, c - r);
  return w;
}

// Number of non-zero taps of the stencil.
inline int count_nonzero_taps(const std::vector<float> &w) {
  int n = 0;
  for (float v : w)
    n += (v != 0.0f);
  return n;
}

// Banded (Toeplitz) operands for the tensor-core path: one 16x16 matrix per
// (dz, dy, window). Window b in {-1, 0, 1} selects the 16 input columns
// [16*b, 16*b + 16) relative to the 16-column block of the output fragment.
//   B[k][n] = w(dz, dy, 16*b + k - n)  if |16*b + k - n| <= r, else 0.
// Storage index: t = (dzi * (2r+1) + dyi) * 3 + bi, element (k, n) at t*256 + k*16 + n,
// with dzi = dz + rz, dyi = dy + r, bi = b + 1.
// active[t] = 1 when matrix t has at least one non-zero entry; zero matrices are skipped.
template <typename H>
inline void build_band_matrices(int shape, int r, int rz, std::vector<H> &bmat,
                                std::vector<int> &active) {
  const int nz = 2 * rz + 1;
  const int ny = 2 * r + 1;
  const int ntaps = nz * ny * 3;
  bmat.assign(static_cast<size_t>(ntaps) * TC_TILE * TC_TILE, static_cast<H>(0.0f));
  active.assign(ntaps, 0);
  for (int dzi = 0; dzi < nz; ++dzi)
    for (int dyi = 0; dyi < ny; ++dyi)
      for (int bi = 0; bi < 3; ++bi) {
        const int t = (dzi * ny + dyi) * 3 + bi;
        const int dz = dzi - rz;
        const int dy = dyi - r;
        const int b = bi - 1;
        for (int k = 0; k < TC_TILE; ++k)
          for (int n = 0; n < TC_TILE; ++n) {
            const int dx = TC_TILE * b + k - n;
            if (dx < -r || dx > r)
              continue;
            const float w = stencil_weight(shape, dz, dy, dx);
            bmat[t * TC_TILE * TC_TILE + k * TC_TILE + n] = static_cast<H>(w);
            if (w != 0.0f)
              active[t] = 1;
          }
      }
}

// CPU reference with zero padding outside the domain:
//   out[z][y][x] = sum over taps of w(dz,dy,dx) * in[z+dz][y+dy][x+dx].
inline void stencil_reference(int shape, int r, int rz, int D, int H, int W,
                              std::vector<float> &out) {
  const std::vector<float> w = dense_weights(shape, r, rz);
  const int ny = 2 * r + 1;
  out.assign(static_cast<size_t>(D) * H * W, 0.0f);
  for (int z = 0; z < D; ++z)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        float acc = 0.0f;
        for (int a = 0; a < 2 * rz + 1; ++a) {
          const int zz = z + a - rz;
          if (zz < 0 || zz >= D)
            continue;
          for (int b = 0; b < ny; ++b) {
            const int yy = y + b - r;
            if (yy < 0 || yy >= H)
              continue;
            for (int c = 0; c < ny; ++c) {
              const int xx = x + c - r;
              if (xx < 0 || xx >= W)
                continue;
              acc += w[(a * ny + b) * ny + c] * input_value(zz, yy, xx);
            }
          }
        }
        out[(static_cast<size_t>(z) * H + y) * W + x] = acc;
      }
}

// Exact comparison. All values are small integers, so the expected error is 0.
inline bool compare_exact(const float *got, const std::vector<float> &ref) {
  size_t mismatches = 0;
  double max_abs_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (got[i] != ref[i])
      ++mismatches;
    const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (std::isnan(err)) {
      max_abs_err = err;
      continue;
    }
    if (err > max_abs_err)
      max_abs_err = err;
  }
  std::printf("Max abs error: %g, mismatches: %zu\n", max_abs_err, mismatches);
  return mismatches == 0;
}

#endif // STENCIL_TC_REFERENCE_H
