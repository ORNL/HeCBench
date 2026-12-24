// Mixed-precision FP64 emulation for DMRG (arXiv:2510.04795): device kernels.
// The benchmark stages are in ../dmrg-cuda/dmrg.h.

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include "dmrg.h"

namespace blas = oneapi::mkl::blas::column_major;
using oneapi::mkl::transpose;

// Exponent scans are cut into chunks along K so that long rows and columns
// still give enough parallelism.
static constexpr int kScanChunk = 64;
// Each work-item packs 8 consecutive digits along K into one 64-bit store.
static constexpr int kPack = 8;
static constexpr int kTile = 64;
// Exponents start here; an all-zero row or column keeps it.
static constexpr int kNoExponent = static_cast<int>(0x80808080u);

inline void max_exponent(int& dst, double v) {
  if (!(v > 0.0)) return;
  int e = 0;
  sycl::frexp(v, sycl::address_space_cast<sycl::access::address_space::private_space,
                                          sycl::access::decorated::no>(&e));
  sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(dst).fetch_max(e);
}

// Balanced base-256 digits of x * 2^(fraction_bits - e), least significant
// first; carries propagate through the arithmetic shift.
inline int64_t to_fixed(double x, int e, int bits) {
  return e == kNoExponent ? 0 : static_cast<int64_t>(sycl::rint(sycl::ldexp(x, bits - e)));
}

inline uint64_t next_digit(int64_t& m) {
  const int8_t d = static_cast<int8_t>(m & 0xff);
  m = (m - d) >> 8;
  return static_cast<uint8_t>(d);
}

static inline int blocks(int n, int size) { return (n + size - 1) / size; }

// Device buffer that only grows.
struct Buffer {
  sycl::queue& q;
  void* ptr = nullptr;
  size_t bytes = 0;
  explicit Buffer(sycl::queue& queue) : q(queue) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T>
  T* get(size_t count) {
    if (count * sizeof(T) > bytes) {
      release();
      bytes = count * sizeof(T);
      ptr = sycl::malloc_device(bytes, q);
      if (!ptr) {
        fprintf(stderr, "Device allocation of %zu bytes failed\n", bytes);
        std::exit(1);
      }
    }
    return static_cast<T*>(ptr);
  }
  void release() {
    if (!ptr) return;
    q.wait();
    sycl::free(ptr, q);
    ptr = nullptr;
  }
  ~Buffer() { release(); }
};

class GpuBackend {
 public:
  GpuBackend()
#ifdef USE_GPU
      : q(sycl::gpu_selector_v, sycl::property::queue::in_order()),
#else
      : q(sycl::cpu_selector_v, sycl::property::queue::in_order()),
#endif
        bufExpA(q), bufExpB(q), bufA(q), bufB(q), bufC(q), bufOffset(q) {
    q.memset(bufOffset.get<int32_t>(1), 0, sizeof(int32_t)).wait();
  }

  double* alloc(size_t n) {
    double* p = sycl::malloc_device<double>(n, q);
    if (!p) {
      fprintf(stderr, "Device allocation of %zu doubles failed\n", n);
      std::exit(1);
    }
    return p;
  }
  void release(double* p) {
    q.wait();
    sycl::free(p, q);
  }
  void sync() { q.wait(); }
  void upload(double* dst, const double* src, size_t n) {
    q.memcpy(dst, src, n * sizeof(double)).wait();
  }
  void download(double* dst, const double* src, size_t n) {
    q.memcpy(dst, src, n * sizeof(double)).wait();
  }
  void axpby(size_t n, double a, const double* x, double b, double* y) {
    q.parallel_for(sycl::nd_range<1>((n + 255) / 256 * 256, 256), [=](sycl::nd_item<1> item) {
      const size_t i = item.get_global_id(0);
      if (i < n) y[i] = a * x[i] + b * y[i];
    });
  }
  bool has_vendor_emulation() const { return false; }

  void dgemm(Mode mode, int M, int N, int K, const double* A, const double* B, double* C) {
    if (mode.kind == Kind::Ozaki)
      ozaki(M, N, K, mode.S, A, B, C);
    else
      blas::gemm(q, transpose::nontrans, transpose::nontrans, M, N, K, 1.0, A, M, B, K, 0.0,
                 C, M);
  }

 private:
  // Digits of `src`, packed along K. With `trans`, src is M x K and is read
  // across its rows; otherwise it is K x M and is read down its columns.
  void split(bool trans, int M, int K, int ld, int S, int bits, const double* src,
             const int* exps, uint64_t* slices) {
    const int words = ld / kPack;
    const size_t slice_words = static_cast<size_t>(words) * M;
    auto body = [=](int vec, int word) {
      const int e = exps[vec];
      int64_t m[kPack];
      for (int i = 0; i < kPack; ++i) {
        const int k = word * kPack + i;
        m[i] = 0;
        if (k < K)
          m[i] = to_fixed(trans ? src[vec + static_cast<size_t>(k) * M]
                                : src[k + static_cast<size_t>(vec) * K], e, bits);
      }
      const size_t dst = word + static_cast<size_t>(vec) * words;
      for (int s = S - 1; s >= 0; --s) {
        uint64_t w = 0;
        for (int i = 0; i < kPack; ++i) w |= next_digit(m[i]) << (8 * i);
        slices[s * slice_words + dst] = w;
      }
    };
    // The fastest-varying index follows the contiguous direction of src.
    if (trans)
      // One work-group handles a kTile x kTile tile.
      q.parallel_for(sycl::nd_range<2>(sycl::range<2>(words, blocks(M, kTile) * kTile),
                                       sycl::range<2>(kTile / kPack, kTile)),
                     [=](sycl::nd_item<2> item) {
        const int row = static_cast<int>(item.get_global_id(1));
        if (row < M) body(row, static_cast<int>(item.get_global_id(0)));
      });
    else
      // One work-group handles 128 words of a column.
      q.parallel_for(sycl::nd_range<2>(sycl::range<2>(M, blocks(words, 128) * 128),
                                       sycl::range<2>(1, 128)),
                     [=](sycl::nd_item<2> item) {
        const int word = static_cast<int>(item.get_global_id(1));
        if (word < words) body(static_cast<int>(item.get_global_id(0)), word);
      });
  }

  void ozaki(int M, int N, int K, int S, const double* A, const double* B, double* C) {
    const int bits = fraction_bits(S);
    const int ld = blocks(K, kTile) * kTile;
    const size_t sizeA = static_cast<size_t>(ld) * M, sizeB = static_cast<size_t>(ld) * N;
    int* expA = bufExpA.get<int>(M);
    int* expB = bufExpB.get<int>(N);
    int8_t* sA = bufA.get<int8_t>(sizeA * S);
    int8_t* sB = bufB.get<int8_t>(sizeB * S);
    int32_t* C32 = bufC.get<int32_t>(static_cast<size_t>(M) * N);
    const int32_t* offset = bufOffset.get<int32_t>(1);

    q.memset(expA, 0x80, M * sizeof(int));
    q.memset(expB, 0x80, N * sizeof(int));
    const int chunks = blocks(K, kScanChunk);
    const sycl::range<2> row_group(1, 256), chunk_group(1, 64);
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(chunks, blocks(M, 256) * 256), row_group),
                   [=](sycl::nd_item<2> item) {
      const int row = static_cast<int>(item.get_global_id(1));
      if (row >= M) return;
      const int k0 = static_cast<int>(item.get_global_id(0)) * kScanChunk;
      const int k1 = std::min(K, k0 + kScanChunk);
      double mx = 0.0;
      for (int k = k0; k < k1; ++k)
        mx = sycl::fmax(mx, sycl::fabs(A[row + static_cast<size_t>(k) * M]));
      max_exponent(expA[row], mx);
    });
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(N, blocks(chunks, 64) * 64), chunk_group),
                   [=](sycl::nd_item<2> item) {
      const size_t col = item.get_global_id(0);
      const int k0 = static_cast<int>(item.get_global_id(1)) * kScanChunk;
      if (k0 >= K) return;
      const int k1 = std::min(K, k0 + kScanChunk);
      double mx = 0.0;
      for (int k = k0; k < k1; ++k)
        mx = sycl::fmax(mx, sycl::fabs(B[k + col * K]));
      max_exponent(expB[col], mx);
    });
    split(true, M, K, ld, S, bits, A, expA, reinterpret_cast<uint64_t*>(sA));
    split(false, N, K, ld, S, bits, B, expB, reinterpret_cast<uint64_t*>(sB));

    // Products with sa + sb = d share the scale 2^(eA + eB - 8d - 12). Those
    // with d >= S lie below the precision of the inputs and are skipped.
    // Smallest terms are added first.
    const int max_products = std::max(1, kMaxInt32Terms / K);
    bool first = true;
    for (int d = S - 1; d >= 0; --d)
      for (int sa = 0; sa <= d;) {
        const int end = std::min(d + 1, sa + max_products);
        for (float beta = 0.0f; sa < end; ++sa, beta = 1.0f)
          blas::gemm_bias(q, transpose::trans, transpose::nontrans, oneapi::mkl::offset::fix,
                          M, N, K, 1.0f, sA + sizeA * sa, ld, int8_t(0),
                          sB + sizeB * (d - sa), ld, int8_t(0), beta, C32, M, offset);
        const int shift = 8 * d + 12;
        const bool init = first;
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(N, blocks(M, 256) * 256), row_group),
                       [=](sycl::nd_item<2> item) {
          const int row = static_cast<int>(item.get_global_id(1));
          if (row >= M) return;
          const size_t col = item.get_global_id(0);
          const size_t idx = row + col * M;
          const int ea = expA[row], eb = expB[col];
          double t = 0.0;
          if (ea != kNoExponent && eb != kNoExponent)
            t = sycl::ldexp(static_cast<double>(C32[idx]), ea + eb - shift);
          C[idx] = init ? t : C[idx] + t;
        });
        first = false;
      }
  }

  sycl::queue q;
  Buffer bufExpA, bufExpB, bufA, bufB, bufC, bufOffset;
};

int main(int argc, char** argv) {
  int D, repeat;
  parse_args(argc, argv, D, repeat);
  try {
    GpuBackend backend;
    return run_benchmark(backend, D, repeat) ? 0 : 1;
  } catch (const std::exception& e) {
    fprintf(stderr, "SYCL exception: %s\n", e.what());
    return 1;
  }
}
