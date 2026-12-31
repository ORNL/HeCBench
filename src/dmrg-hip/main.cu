// Mixed-precision FP64 emulation for DMRG (arXiv:2510.04795): device kernels.
// The benchmark stages are in ../dmrg-cuda/dmrg.h.

#include <hip/hip_runtime.h>
#define HIPBLAS_V2  // hipblasGemmEx with hipDataType before hipBLAS 3
#include <hipblas/hipblas.h>
#include "dmrg.h"

#define HIP_CHECK(x)                                               \
  do {                                                              \
    hipError_t e_ = (x);                                           \
    if (e_ != hipSuccess) {                                        \
      fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, \
              hipGetErrorString(e_));                              \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

#define BLAS_CHECK(x)                                                   \
  do {                                                                  \
    hipblasStatus_t s_ = (x);                                            \
    if (s_ != HIPBLAS_STATUS_SUCCESS) {                                  \
      fprintf(stderr, "BLAS error %s:%d: %d\n", __FILE__, __LINE__, s_); \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

// Exponent scans are cut into chunks along K so that long rows and columns
// still give enough parallelism.
static constexpr int kScanChunk = 64;
// Each thread packs 8 consecutive digits along K into one 64-bit store.
static constexpr int kPack = 8;
static constexpr int kTile = 64;
// Exponents start here (memset byte 0x80); an all-zero row or column keeps it.
static constexpr int kNoExponent = static_cast<int>(0x80808080u);

__device__ inline int exponent_of(double v) {
  int e = kNoExponent;
  if (v > 0.0) frexp(v, &e);
  return e;
}

// Balanced base-256 digits of x * 2^(fraction_bits - e), least significant
// first; carries propagate through the arithmetic shift.
__device__ inline long long to_fixed(double x, int e, int bits) {
  return e == kNoExponent ? 0LL : llrint(ldexp(x, bits - e));
}

__device__ inline unsigned long long next_digit(long long& m) {
  const signed char d = static_cast<signed char>(m & 0xff);
  m = (m - d) >> 8;
  return static_cast<unsigned char>(d);
}

__global__ void row_exponents(int M, int K, const double* __restrict__ A,
                              int* __restrict__ expA) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int k0 = blockIdx.y * kScanChunk, k1 = min(K, k0 + kScanChunk);
  double mx = 0.0;
  for (int k = k0; k < k1; ++k) mx = fmax(mx, fabs(A[row + static_cast<size_t>(k) * M]));
  atomicMax(&expA[row], exponent_of(mx));
}

__global__ void col_exponents(int K, int N, const double* __restrict__ B,
                              int* __restrict__ expB) {
  const int col = blockIdx.y;
  const int k0 = (blockIdx.x * blockDim.x + threadIdx.x) * kScanChunk;
  if (k0 >= K) return;
  const int k1 = min(K, k0 + kScanChunk);
  const double* b = B + static_cast<size_t>(col) * K;
  double mx = 0.0;
  for (int k = k0; k < k1; ++k) mx = fmax(mx, fabs(b[k]));
  atomicMax(&expB[col], exponent_of(mx));
}

// Digits of A, stored transposed (ld x M per slice) so that the INT8 GEMM reads
// both operands contiguously along K. One block handles a kTile x kTile tile.
__global__ void split_A(int M, int K, int ld, int S, int bits,
                        const double* __restrict__ A, const int* __restrict__ expA,
                        unsigned long long* __restrict__ slices) {
  const int row = blockIdx.x * kTile + threadIdx.x % kTile;
  const int word = blockIdx.y * (kTile / kPack) + threadIdx.x / kTile;
  if (row >= M || word >= ld / kPack) return;
  const int e = expA[row];
  long long m[kPack];
  for (int i = 0; i < kPack; ++i) {
    const int k = word * kPack + i;
    m[i] = k < K ? to_fixed(A[row + static_cast<size_t>(k) * M], e, bits) : 0LL;
  }
  const size_t words = static_cast<size_t>(ld / kPack) * M;
  const size_t dst = word + static_cast<size_t>(row) * (ld / kPack);
  for (int s = S - 1; s >= 0; --s) {
    unsigned long long w = 0;
    for (int i = 0; i < kPack; ++i) w |= next_digit(m[i]) << (8 * i);
    slices[s * words + dst] = w;
  }
}

__global__ void split_B(int K, int N, int ld, int S, int bits,
                        const double* __restrict__ B, const int* __restrict__ expB,
                        unsigned long long* __restrict__ slices) {
  const int col = blockIdx.y;
  const int word = blockIdx.x * blockDim.x + threadIdx.x;
  if (word >= ld / kPack) return;
  const int e = expB[col];
  long long m[kPack];
  for (int i = 0; i < kPack; ++i) {
    const int k = word * kPack + i;
    m[i] = k < K ? to_fixed(B[k + static_cast<size_t>(col) * K], e, bits) : 0LL;
  }
  const size_t words = static_cast<size_t>(ld / kPack) * N;
  const size_t dst = word + static_cast<size_t>(col) * (ld / kPack);
  for (int s = S - 1; s >= 0; --s) {
    unsigned long long w = 0;
    for (int i = 0; i < kPack; ++i) w |= next_digit(m[i]) << (8 * i);
    slices[s * words + dst] = w;
  }
}

__global__ void accumulate(int M, const int* __restrict__ C32, double* __restrict__ C,
                           const int* __restrict__ expA, const int* __restrict__ expB,
                           int shift, bool first) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int col = blockIdx.y;
  const size_t idx = row + static_cast<size_t>(col) * M;
  const int ea = expA[row], eb = expB[col];
  double t = 0.0;
  if (ea != kNoExponent && eb != kNoExponent)
    t = ldexp(static_cast<double>(C32[idx]), ea + eb - shift);
  C[idx] = first ? t : C[idx] + t;
}

__global__ void axpby_kernel(size_t n, double a, const double* __restrict__ x, double b,
                             double* __restrict__ y) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + b * y[i];
}

static inline int blocks(int n, int size) { return (n + size - 1) / size; }

// Device buffer that only grows.
struct Buffer {
  void* ptr = nullptr;
  size_t bytes = 0;
  template <class T>
  T* get(size_t count) {
    if (count * sizeof(T) > bytes) {
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipFree(ptr));
      bytes = count * sizeof(T);
      HIP_CHECK(hipMalloc(&ptr, bytes));
    }
    return static_cast<T*>(ptr);
  }
  ~Buffer() { (void)hipFree(ptr); }
};

class GpuBackend {
 public:
  GpuBackend() { BLAS_CHECK(hipblasCreate(&handle)); }
  GpuBackend(const GpuBackend&) = delete;
  GpuBackend& operator=(const GpuBackend&) = delete;
  ~GpuBackend() { (void)hipblasDestroy(handle); }

  double* alloc(size_t n) {
    double* p = nullptr;
    HIP_CHECK(hipMalloc(&p, n * sizeof(double)));
    return p;
  }
  void release(double* p) { HIP_CHECK(hipFree(p)); }
  void sync() { HIP_CHECK(hipDeviceSynchronize()); }
  void upload(double* dst, const double* src, size_t n) {
    HIP_CHECK(hipMemcpy(dst, src, n * sizeof(double), hipMemcpyHostToDevice));
  }
  void download(double* dst, const double* src, size_t n) {
    HIP_CHECK(hipMemcpy(dst, src, n * sizeof(double), hipMemcpyDeviceToHost));
  }
  void axpby(size_t n, double a, const double* x, double b, double* y) {
    axpby_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(n, a, x, b, y);
    HIP_CHECK(hipGetLastError());
  }

  bool has_vendor_emulation() const {
    return false;
  }

  void dgemm(Mode mode, int M, int N, int K, const double* A, const double* B, double* C) {
    if (mode.kind == Kind::Ozaki) {
      ozaki(M, N, K, mode.S, A, B, C);
      return;
    }
    const double one = 1.0, zero = 0.0;
    BLAS_CHECK(hipblasDgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, M, N, K, &one, A, M, B, K,
                           &zero, C, M));
  }

 private:
  void ozaki(int M, int N, int K, int S, const double* A, const double* B, double* C) {
    const int bits = fraction_bits(S);
    const int ld = blocks(K, kTile) * kTile;
    const size_t sizeA = static_cast<size_t>(ld) * M, sizeB = static_cast<size_t>(ld) * N;
    int* expA = bufExpA.get<int>(M);
    int* expB = bufExpB.get<int>(N);
    signed char* sA = bufA.get<signed char>(sizeA * S);
    signed char* sB = bufB.get<signed char>(sizeB * S);
    int* C32 = bufC.get<int>(static_cast<size_t>(M) * N);

    HIP_CHECK(hipMemsetAsync(expA, 0x80, M * sizeof(int)));
    HIP_CHECK(hipMemsetAsync(expB, 0x80, N * sizeof(int)));
    row_exponents<<<dim3(blocks(M, 256), blocks(K, kScanChunk)), 256>>>(M, K, A, expA);
    col_exponents<<<dim3(blocks(blocks(K, kScanChunk), 64), N), 64>>>(K, N, B, expB);
    split_A<<<dim3(blocks(M, kTile), ld / kTile), kTile * kTile / kPack>>>(
        M, K, ld, S, bits, A, expA, reinterpret_cast<unsigned long long*>(sA));
    split_B<<<dim3(blocks(ld / kPack, 128), N), 128>>>(
        K, N, ld, S, bits, B, expB, reinterpret_cast<unsigned long long*>(sB));

    // Products with sa + sb = d share the scale 2^(eA + eB - 8d - 12). Those
    // with d >= S lie below the precision of the inputs and are skipped.
    // Smallest terms are added first.
    const int max_products = std::max(1, kMaxInt32Terms / K);
    const int one = 1;
    bool first = true;
    for (int d = S - 1; d >= 0; --d)
      for (int sa = 0; sa <= d;) {
        const int end = std::min(d + 1, sa + max_products);
        for (int beta = 0; sa < end; ++sa, beta = 1)
          BLAS_CHECK(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, M, N, K, &one,
                                  sA + sizeA * sa, HIP_R_8I, ld,
                                  sB + sizeB * (d - sa), HIP_R_8I, ld, &beta,
                                  C32, HIP_R_32I, M, HIPBLAS_COMPUTE_32I,
                                  HIPBLAS_GEMM_DEFAULT));
        accumulate<<<dim3(blocks(M, 256), N), 256>>>(M, C32, C, expA, expB, 8 * d + 12, first);
        first = false;
      }
    HIP_CHECK(hipGetLastError());
  }

  hipblasHandle_t handle;
  Buffer bufExpA, bufExpB, bufA, bufB, bufC;
};

int main(int argc, char** argv) {
  int D, repeat;
  parse_args(argc, argv, D, repeat);
  GpuBackend backend;
  return run_benchmark(backend, D, repeat) ? 0 : 1;
}
